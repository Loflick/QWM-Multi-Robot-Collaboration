"""The fast loop of jev/LABELS.md section 4 for one body (jev/design/RETRY_LOOP.md).

Usage: QWM_PYTHON=<python of the QWM environment> retry_loop.py <body folder> <loop name>
           --motion <file> --lookahead {1,2} --weight-form {fixed,filter,rank}
           [--weight w | --reject r | --tol t] [--extra-candidates n] [--retries 3] [--labels tests]

The body folder is one body folder of first_run.sh that holds the development scenes of
rule_scenes.py: results/eval_development.json and results/scenes_development.npz. The script labels
each failed scene and evaluates the scenes again with the penalties of the labels (the planner
hook, the same seeds). It records that retry, labels each scene that failed again, and goes on
until the count of retries. --motion is the motion file of readout.py, relative to the body
folder. The hook arguments have no default (jev/design/PLANNER_HOOK.md section 10).
The script writes results/loop_<name>.json and the files of each retry. A file that exists is not
made again, so the same command continues a loop that stopped. A retry needs the GPU. Run the
script when no training runs.
"""
import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np

import deliver_labels
from action_rules import RULES, run_rule
from first_run_summary import SCENE_SETS, read_run_env

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FORMAT = 1
SET = "development"  # the scenes of the loop. A report scene is not used before the label list is frozen.
VALUE_OF = {"fixed": "weight", "filter": "reject", "rank": "tol"}  # the argument that each weight form reads
RECORD_KEYS = ("success", "length", "seed", "row", "first_seed")
STATES = ("fixed", "practice", "no_label", "open")


class LoopError(Exception):
    """An input or a result is not what the loop expects. The message says what the user does next."""


def stop(message):
    raise LoopError(message)


# ---- the chain of one scene ----------------------------------------------------------------------


def pair(key: str) -> tuple[int, int]:
    batch, row = key.split(":")
    return int(batch), int(row)


def carried(scene: dict, retry: int, order: list[str]) -> list[str]:
    """Return the penalties of retry `retry`: each label of the attempts before it (decision 33)."""
    seen = {label for labels in scene["labels"][:retry] for label in labels}
    return [label for label in order if label in seen]


def is_copy(scene: dict, retry: int, order: list[str]) -> bool:
    """True when the retry has the penalties of the attempt before it, so it repeats that attempt."""
    return retry >= 2 and carried(scene, retry, order) == carried(scene, retry - 1, order)


def status(scene: dict, retries: int) -> str:
    if any(scene["outcome"]):
        return "fixed"
    if scene["labels"] and not scene["labels"][0]:
        return "no_label"  # no penalty exists, so each retry is a copy of the baseline
    if len(scene["outcome"]) >= retries:
        return "practice"
    return "open"


def rule_entries(scenes: dict, keys: list[str], retry: int, order: list[str]) -> dict:
    """Return the rule file of a retry: one entry for each carried penalty of each scene of `keys`."""
    entries = []
    for key in keys:
        batch, row = pair(key)
        entries += [{"penalty": name, "batch": batch, "row": row} for name in carried(scenes[key], retry, order)]
    return {"active": entries}


def summary(scenes: dict, retries: int, order: list[str]) -> dict:
    """Return the counts of the loop: the scenes of each state, and the outcome for each first label."""
    states = {key: status(scene, retries) for key, scene in scenes.items()}
    fixed_at = [scene["outcome"].index(True) + 1 for scene in scenes.values() if any(scene["outcome"])]
    by_label = {}
    for name in order:
        keys = [key for key, scene in scenes.items() if scene["labels"] and name in scene["labels"][0]]
        by_label[name] = {"scenes": len(keys), **{state: sum(states[k] == state for k in keys) for state in ("fixed", "practice", "open")}}
    return {"failed": len(scenes), **{state: sum(v == state for v in states.values()) for state in STATES},
            "fixed_at_retry": {str(r): fixed_at.count(r) for r in range(1, retries + 1)}, "first_labels": by_label}


# ---- the files ------------------------------------------------------------------------------------


def read_record(path: str) -> dict:
    """Return the outcome arrays of a record, and `index`: the place of each scene key in them."""
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in RECORD_KEYS if key not in data.files]
            record = {key: data[key] for key in RECORD_KEYS if key in data.files}
            record["hook"] = int(data["hook"]) if "hook" in data.files else 0
            # A record from before the task seam has no task name: it is a Deliver record (jev/design/KIT.md section 9).
            record["task"] = str(data["task"]) if "task" in data.files else "deliver"
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as err:
        stop(f"Cannot read the record {path}: {err}. Nothing more ran. Remove this file and make it again.")
    if missing:
        stop(f"The record {path} has no keys {missing}. Nothing more ran. Make it with record_scenes.py of this commit.")
    first = int(record["first_seed"])
    record["index"] = {f"{int(seed) - first}:{int(row)}": i for i, (seed, row) in enumerate(zip(record["seed"], record["row"]))}
    return record


def read_json(path: str, what: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as err:
        stop(f"Cannot read {what} {path}: {err}. Nothing more ran. Remove this file, then run the same command again.")
    if not isinstance(data, dict):
        stop(f"{what} {path} holds no JSON object. Nothing more ran. Remove this file, then run the same command again.")
    return data


def write_json(path: str, data: dict) -> None:
    """Write under another name and then move, so a stopped run leaves no cut file."""
    part = f"{path}.tmp{os.getpid()}"
    with open(part, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(part, path)


def write_rules(path: str, rules: dict) -> None:
    """Write the rule file of a retry. Stop when a file is there that does not come from this chain."""
    if not os.path.exists(path):
        write_json(path, rules)
    elif read_json(path, "the rule file") != rules:
        stop(f"The rule file {path} differs from the labels of the loop file. Nothing more ran. "
             "Remove the rule file, the evaluation, and the record of this retry, then run the same command again.")


def load_state(path: str, setting: dict, failed: list[str]) -> dict:
    """Return the saved loop, or a new one. Stop when the saved loop is another loop."""
    if not os.path.exists(path):
        return {"format": FORMAT, "setting": setting, "scenes": {key: {"labels": [], "outcome": []} for key in failed},
                "label_calls": {}, "retries": []}
    state = read_json(path, "the loop file")
    held = state.get("setting") if isinstance(state.get("setting"), dict) else {}
    differ = sorted(key for key in set(setting) | set(held) if setting.get(key) != held.get(key))
    if state.get("format") != FORMAT or differ:
        stop(f"The loop file {path} holds another loop: {', '.join(differ) or 'the format'} differs. Nothing ran. "
             "Give another loop name for other arguments.")
    if sorted(state.get("scenes", {})) != sorted(failed):
        stop(f"The loop file {path} holds other failed scenes than the baseline record. Nothing ran. "
             "Give another loop name.")
    return state


@contextlib.contextmanager
def lock(path: str):
    """Refuse a second run of the same loop at the same time: two runs put two jobs on the GPU."""
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stop(f"The lock file {path} exists: another run of this loop is active, or one was killed. Nothing ran. "
             "Wait for that run, or remove the lock file when no loop runs.")
    os.close(handle)
    try:
        yield
    finally:
        os.remove(path)


# ---- the steps of one retry -----------------------------------------------------------------------


def label_attempt(scenes: dict, keys: list[str], attempt: int, order: list[str], record_of, label_fn) -> int:
    """Give each scene of `keys` the labels of `attempt`. Return the count of scenes that the source labelled.

    A copy repeats the attempt before it, so it takes those labels and the source does not see it."""
    need = [key for key in keys if len(scenes[key]["labels"]) == attempt]
    ask = [key for key in need if not is_copy(scenes[key], attempt, order)]
    found = {}
    if ask:
        path, record = record_of(attempt)
        answers = label_fn(path, [record["index"][key] for key in ask])
        for key in ask:
            labels = answers[record["index"][key]]
            unknown = [label for label in labels if label not in order]
            if unknown:
                stop(f"The label source gave {unknown} for the scene {key}, and the penalties are {order}. "
                     "Nothing more ran. Give the source the label list of the task card.")
            found[key] = [label for label in order if label in labels]
    for key in need:
        scenes[key]["labels"].append(found[key] if key in found else list(scenes[key]["labels"][attempt - 1]))
    return len(ask)


def check_retry(result: dict, record: dict, base: dict, before: dict, scenes: dict, active: list[str],
                retry: int, order: list[str], want: dict, names: tuple[str, str]) -> None:
    """Stop when the files of a retry do not show this retry (jev/design/RETRY_LOOP.md section 6)."""
    result_file, record_file = names
    again = "Remove the evaluation and the record of this retry, then run the same command again."
    held = result.get("args", {})
    wrong = [f"{key} is {held.get(key)!r} and not {value!r}" for key, value in want.items() if held.get(key) != value]
    if wrong:
        stop(f"The evaluation {result_file} is not the evaluation of retry {retry}: {'; '.join(wrong)}. Nothing more ran. {again}")
    if record["hook"] != 1 or int(record["first_seed"]) != int(base["first_seed"]) or sorted(record["index"]) != sorted(base["index"]):
        stop(f"The record {record_file} is not a record of retry {retry} on the scenes of the baseline. Nothing more ran. {again}")
    counters = result.get("per_batch_hook_counters") or []
    try:
        seen = {f"{b}:{row}" for b, batch in enumerate(counters) for row, steps in enumerate(batch["active_steps"]) if steps > 0}
    except (KeyError, TypeError):
        stop(f"The evaluation {result_file} has no counter active_steps. Nothing more ran. {again}")
    if seen != set(active):  # this binds the evaluation to the content of the rule file
        stop(f"The evaluation {result_file} had a penalty on in {len(seen)} scenes, and the rule file of retry {retry} "
             f"names {len(active)}; {len(seen ^ set(active))} scenes differ. Nothing more ran. {again}")
    why = ("The code, the device, or the batch size is not the one of the baseline (jev/design/PLANNER_HOOK.md "
           "section 7). Record the baseline again with this code, then start a loop with another name.")
    on = set(active)
    plain = [key for key in base["index"] if key not in on]
    moved = [key for key in plain if bool(record["success"][record["index"][key]]) != bool(base["success"][base["index"][key]])]
    if moved:
        stop(f"In retry {retry}, {len(moved)} scenes with no penalty have another outcome than in the baseline "
             f"(the first is {moved[0]}). Nothing more ran. {why}")
    copies = [key for key in active if is_copy(scenes[key], retry, order)]
    for key in copies:
        now, then = record["index"][key], before["index"][key]
        if bool(record["success"][now]) != bool(before["success"][then]) or int(record["length"][now]) != int(before["length"][then]):
            stop(f"In retry {retry}, the scene {key} has the penalties of the attempt before it and another outcome "
                 f"or length. Nothing more ran. {why}")


def run_loop(folder: str, name: str, setting: dict, order: list[str], label_fn, attempt_fn, log=print) -> dict:
    """Run or continue the loop of one body. Return its state.

    label_fn(record path, scene indices) returns the labels of each index. attempt_fn(retry, rule
    file, evaluation name) makes the evaluation and the record of a retry in results/."""
    results = os.path.join(folder, "results")
    base_file = os.path.join(results, f"scenes_{SET}.npz")
    base = read_record(base_file)
    if base["hook"] or int(base["first_seed"]) != setting["first_seed"] or base["task"] != setting["task"]:
        stop(f"The record {base_file} is not the baseline record of the {SET} scenes of the task {setting['task']}. "
             "Nothing ran. Make it with rule_scenes.py.")
    failed = sorted((key for key, i in base["index"].items() if not base["success"][i]), key=pair)
    records = {0: (base_file, base)}

    def record_of(attempt):
        if attempt not in records:
            path = os.path.join(results, f"scenes_loop_{name}_r{attempt}.npz")
            records[attempt] = (path, read_record(path))
        return records[attempt]

    state_file, retries = os.path.join(results, f"loop_{name}.json"), setting["retries"]
    with lock(os.path.join(results, f"loop_{name}.lock")):
        state = load_state(state_file, setting, failed)
        scenes = state["scenes"]
        for retry in range(1, retries + 1):
            waiting = [key for key in failed if status(scenes[key], retries) == "open" and len(scenes[key]["outcome"]) == retry - 1]
            if not waiting:
                continue  # a loop that continues has this retry already, or no scene is open
            asked = label_attempt(scenes, waiting, retry - 1, order, record_of, label_fn)
            state["label_calls"][str(retry - 1)] = state["label_calls"].get(str(retry - 1), 0) + asked
            write_json(state_file, state)
            active = [key for key in waiting if status(scenes[key], retries) == "open"]
            if not active:
                continue  # no scene of this retry has a label
            rules_name, eval_name = f"loop_{name}_rules{retry}.json", f"eval_loop_{name}_r{retry}"
            write_rules(os.path.join(results, rules_name), rule_entries(scenes, active, retry, order))
            result_file = os.path.join(results, eval_name + ".json")
            record_file = os.path.join(results, f"scenes_loop_{name}_r{retry}.npz")
            if not (os.path.exists(result_file) and os.path.exists(record_file)):
                log(f"retry {retry}: {len(active)} scenes with a penalty")
                attempt_fn(retry, os.path.join("results", rules_name), eval_name)
            record = record_of(retry)[1]
            want = {**setting["eval_args"], "rules": os.path.join("results", rules_name)}
            check_retry(read_json(result_file, "the evaluation"), record, base, record_of(retry - 1)[1], scenes,
                        active, retry, order, want, (result_file, record_file))
            copies = sum(is_copy(scenes[key], retry, order) for key in active)
            for key in active:
                scenes[key]["outcome"].append(bool(record["success"][record["index"][key]]))
            state["retries"] = state["retries"][: retry - 1] + [{
                "retry": retry, "active": len(active), "copies": copies,
                "fixed": sum(scenes[key]["outcome"][-1] for key in active),
                "steps_of_active": int(sum(int(record["length"][record["index"][key]]) for key in active))}]
            write_json(state_file, state)
        state["summary"] = summary(scenes, retries, order)
        write_json(state_file, state)
    return state


# ---- the label sources and the real retry ----------------------------------------------------------


def tests_source(task: str):
    """The written tests on the state of the simulator: the exact labels (jev/LABELS.md section 10.3, step 4)."""
    if task != "deliver":
        stop(f"The task {task} has no written tests of labels. Nothing ran. Write its label list and tests first.")

    def labels(path, indices):
        try:
            record = deliver_labels.load_record(path)
            return {i: list(deliver_labels.label_scene(record, i)) for i in indices}
        except deliver_labels.LabelError as err:
            stop(f"{err} Nothing more ran.")
    return labels


SOURCES = {"tests": (tests_source, [name for name in deliver_labels.LABELS if name != "none"])}


def rule_of(args: dict) -> str:
    for rule, (_, _, held) in RULES.items():
        if all(args.get(key) == value for key, value in held.items()):
            return rule
    stop(f"The saved evaluation has the arguments depth {args.get('depth')!r}, policy {args.get('policy')!r}, and scorer "
         f"{args.get('scorer')!r}. They name no rule of {', '.join(RULES)}. Nothing ran.")


def hook_flags(hook: dict) -> list[str]:
    flags = ["--hook", "--source", "model", "--motion", hook["motion"], "--lookahead", str(hook["lookahead"]),
             "--weight-form", hook["weight_form"], "--" + VALUE_OF[hook["weight_form"]], str(hook[VALUE_OF[hook["weight_form"]]])]
    if hook["extra_candidates"] is not None:
        flags += ["--extra-candidates", str(hook["extra_candidates"])]
    return flags


def real_attempt(folder: str, settings: dict, args: dict, rule: str, hook: dict, python: str):
    """Return attempt_fn: one evaluation with the hook, and its record, as two processes."""
    def attempt(retry, rules_file, eval_name):
        os.makedirs(os.path.join(folder, "results", "logs"), exist_ok=True)
        run_rule(folder, settings, rule, eval_name + ".json", args, args["seed"], python, stop,
                 extra=[*hook_flags(hook), "--rules", rules_file])
        record = os.path.join(folder, "results", f"scenes_{eval_name[len('eval_'):]}.npz")
        if not os.path.exists(record):
            done = subprocess.run([python, os.path.join(HERE, "record_scenes.py"), folder, "--eval", eval_name, "--hook-run"])
            if done.returncode != 0:
                stop(f"record_scenes.py failed for retry {retry} of {folder}. See its message above. "
                     "Nothing more ran. Run the same command again after the fix.")
    return attempt


def prepare(a) -> tuple:
    """Check the arguments and the body folder. Return what run_loop and real_attempt need."""
    if not re.fullmatch(r"[a-z0-9_]+", a.name):
        stop(f"The loop name is {a.name!r}. Nothing ran. Use small letters, digits, and the underscore.")
    if a.retries < 1:
        stop(f"--retries is {a.retries}. Nothing ran. Give 1 or more.")
    value_key = VALUE_OF[a.weight_form]
    if getattr(a, value_key) is None:
        stop(f"The weight form {a.weight_form} needs --{value_key}. Nothing ran. This value has no default.")
    if os.path.isabs(a.motion) or not os.path.exists(os.path.join(a.folder, a.motion)):
        stop(f"The motion file {a.motion} is not a file below the body folder {a.folder}. Nothing ran. Give its path "
             "relative to the body folder. Make it with readout.py <body folder> <out.json> --eval eval_development.")
    python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment. Nothing ran.")
    env_file = os.path.join(a.folder, "run.env")
    if not os.path.exists(env_file):
        stop(f"The file {env_file} does not exist. Nothing ran. Give a body folder of first_run.sh.")
    settings = read_run_env(env_file)
    base_eval = os.path.join(a.folder, "results", f"eval_{SET}.json")
    if not os.path.exists(base_eval):
        stop(f"The file {base_eval} does not exist. Nothing ran. Make the {SET} scenes with rule_scenes.py first.")
    args = read_json(base_eval, "the baseline evaluation").get("args")
    first = SCENE_SETS[SET].start
    if not isinstance(args, dict) or args.get("hook") or args.get("seed") != first:
        stop(f"The file {base_eval} is not a baseline evaluation of the {SET} scenes (seed {first}, no hook). Nothing ran. "
             "Make it with rule_scenes.py.")
    rule = rule_of(args)
    if rule not in ("sample", "mean") and a.extra_candidates is not None:
        stop(f"--extra-candidates is for the rules sample and mean, and this body acts with {rule}. Nothing ran. Leave it out.")
    if rule in ("sample", "mean") and a.extra_candidates is None:
        stop(f"This body acts with the rule {rule}, which needs --extra-candidates. Nothing ran. This value has no default.")

    sys.path.insert(0, ROOT)
    from jev.workshop.hook import penalties_of
    from jev.workshop.motion import RULE_ARGS, TASK, sha256

    make_source, order = SOURCES[a.labels]
    missing = [label for label in order if label not in penalties_of(TASK)]
    if missing:
        stop(f"The labels {', '.join(missing)} have no penalty: penalties_of({TASK!r}) of jev/workshop/hook.py holds "
             f"{sorted(penalties_of(TASK))}. Nothing ran. Write one penalty for each label of the task card first "
             "(jev/LABELS.md decision 10).")
    hook = {"motion": a.motion, "lookahead": a.lookahead, "weight_form": a.weight_form, value_key: getattr(a, value_key),
            "extra_candidates": a.extra_candidates}
    eval_args = {"seed": first, "envs": args["envs"], "batches": args["batches"], "ckpt": args["ckpt"], "wm": "trained",
                 **{key: args[key] for key in RULE_ARGS}, "hook": True, "source": "model", **hook}
    setting = {"body": settings.get("QWM_BODY"), "task": TASK, "scene_set": SET, "first_seed": first, "rule": rule,
               "ckpt_sha256": sha256(os.path.join(a.folder, args["ckpt"])), "labels": a.labels, "label_order": order,
               "retries": a.retries, "eval_args": eval_args}
    return setting, order, make_source(TASK), real_attempt(a.folder, settings, args, rule, hook, python)


def report(state: dict) -> str:
    s = state["summary"]
    lines = [f"{state['setting']['body']}: {s['failed']} failed scenes; fixed {s['fixed']}, practice {s['practice']}, "
             f"no label {s['no_label']}, open {s['open']}"]
    lines += [f"  retry {r['retry']}: {r['active']} scenes with a penalty ({r['copies']} copies), fixed {r['fixed']}"
              for r in state["retries"]]
    lines += [f"  first label {name}: {row['scenes']} scenes, fixed {row['fixed']}, practice {row['practice']}"
              for name, row in s["first_labels"].items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="The fast loop of one body: label, retry with the penalties, label again.")
    p.add_argument("folder", help="one body folder of first_run.sh")
    p.add_argument("name", help="the name of the loop: small letters, digits, and the underscore")
    p.add_argument("--motion", required=True, help="the motion file, relative to the body folder")
    p.add_argument("--lookahead", type=int, choices=[1, 2], required=True)
    p.add_argument("--weight-form", choices=sorted(VALUE_OF), required=True)
    p.add_argument("--weight", type=float, default=None, help="the value of the form fixed")
    p.add_argument("--reject", type=float, default=None, help="the value of the form filter")
    p.add_argument("--tol", type=float, default=None, help="the value of the form rank")
    p.add_argument("--extra-candidates", type=int, default=None, help="the rules sample and mean: the count of extra candidates")
    p.add_argument("--retries", type=int, default=3, help="the retries of a scene before it becomes practice data (decision 3)")
    p.add_argument("--labels", choices=sorted(SOURCES), default="tests", help="the label source")
    a = p.parse_args(argv)
    try:
        setting, order, label_fn, attempt_fn = prepare(a)
        state = run_loop(a.folder, a.name, setting, order, label_fn, attempt_fn)
    except LoopError as err:
        print(f"retry_loop.py: {err}", file=sys.stderr)
        return 2
    print(report(state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
