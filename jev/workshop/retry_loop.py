"""The fast loop of jev/LABELS.md section 4 for one body (jev/design/RETRY_LOOP.md).

Usage: QWM_PYTHON=<python of the QWM environment> retry_loop.py <body folder> <loop name>
           --motion <file> --lookahead {1,2} --weight-form {fixed,filter,rank}
           [--weight w | --reject r | --tol t] [--extra-candidates n] [--retries 3] [--labels tests]
           [--only <label> ...]

The body folder is one body folder of first_run.sh that holds the development scenes of
rule_scenes.py: results/eval_development.json and results/scenes_development.npz. The script labels
each failed scene and evaluates the scenes again with the penalties of the labels (the planner
hook, the same seeds). It records that retry, labels each scene that failed again, and goes on
until the count of retries. --motion is the motion file of readout.py, relative to the body
folder. The hook arguments have no default (jev/design/PLANNER_HOOK.md section 10). --only limits
the loop to a part of the label list, for a pilot with the penalties that exist.
The script writes results/loop_<name>.json and the files of each retry. A file that exists is not
made again, so the same command continues a loop that stopped. A retry needs the GPU. Run the
script when no training runs. Do not change the code of a penalty while a loop is not complete.
"""
import argparse
import contextlib
import json
import math
import os
import re
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)  # the code of this checkout, not an installed copy

import deliver_labels  # noqa: E402
from action_rules import RULES, run_rule  # noqa: E402
from first_run_summary import SCENE_SETS, load_json, read_run_env  # noqa: E402

import jev.workshop.hook as planner_hook  # noqa: E402
from jev.workshop.motion import RULE_ARGS, TASK, sha256  # noqa: E402

FORMAT = 1
SET = "development"  # the scenes of the loop. A report scene is not used before the label list is frozen.
VALUE_OF = {"fixed": "weight", "filter": "reject", "rank": "tol"}  # the argument that each weight form reads
RECORD_KEYS = ("success", "length", "seed", "row", "first_seed")
STATE_KEYS = ("format", "setting", "scenes", "label_calls", "retries")
STATES = ("fixed", "practice", "no_label", "open")
AGAIN = "run the same command again"
NOT_THE_BASELINE = ("The code, the device, or the batch size is not the one of the baseline (jev/design/PLANNER_HOOK.md "
                    "section 7). Record the baseline again with this code, then start a loop with another name.")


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


def chain_ok(scene: object) -> bool:
    """True when a saved chain has the form that the loop writes: the labels of each attempt that has an outcome."""
    if not isinstance(scene, dict) or not isinstance(scene.get("labels"), list) or not isinstance(scene.get("outcome"), list):
        return False
    labels, outcome = scene["labels"], scene["outcome"]
    return (len(outcome) <= len(labels) <= len(outcome) + 1 and all(isinstance(v, bool) for v in outcome)
            and all(isinstance(v, list) and all(isinstance(name, str) for name in v) for v in labels))


def rule_entries(scenes: dict, keys: list[str], retry: int, order: list[str]) -> dict:
    """Return the rule file of a retry: one entry for each carried penalty of each scene of `keys`."""
    entries = []
    for key in keys:
        batch, row = pair(key)
        entries += [{"penalty": name, "batch": batch, "row": row} for name in carried(scenes[key], retry, order)]
    return {"active": entries}


def summary(scenes: dict, retries: int, order: list[str]) -> dict:
    """Return the counts of the loop: the scenes of each state, and the outcome for each label of attempt 0."""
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
            record["commit"] = str(data["record_commit"]) if "record_commit" in data.files else ""
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as err:
        stop(f"Cannot read the record {path}: {err}. Nothing more ran. Remove this file, then {AGAIN}.")
    if missing:
        stop(f"The record {path} has no keys {missing}. Nothing more ran. Make it with record_scenes.py of this commit.")
    first = int(record["first_seed"])
    record["index"] = {f"{int(seed) - first}:{int(row)}": i for i, (seed, row) in enumerate(zip(record["seed"], record["row"]))}
    return record


def differing(record: dict, other: dict, keys: list[str]) -> list[str]:
    """Return the scenes of `keys` whose outcome or length in `record` is not the one in `other`."""
    def facts(source, key):
        return bool(source["success"][source["index"][key]]), int(source["length"][source["index"][key]])
    return [key for key in keys if facts(record, key) != facts(other, key)]


def write_json(path: str, data: dict) -> None:
    """Write under another name and then move, so a stopped run leaves no cut file."""
    text = json.dumps(data, indent=1)
    part = f"{path}.tmp{os.getpid()}"
    with open(part, "w") as f:
        f.write(text)
    os.replace(part, path)


def write_rules(path: str, rules: dict) -> None:
    """Write the rule file of a retry or of a control. Stop when a file is there with another content."""
    if not os.path.exists(path):
        write_json(path, rules)
    elif load_json(path, ["active"], stop, AGAIN) != rules:
        stop(f"The rule file {path} on the disk is not the rule file of this run. Nothing more ran. "
             f"Remove the rule file and each file that was made with it, then {AGAIN}. Or give another name.")


def load_state(path: str, setting: dict, failed: list[str]) -> dict:
    """Return the saved loop, or a new one. Stop when the saved loop is another loop or has another form."""
    if not os.path.exists(path):
        return {"format": FORMAT, "setting": setting, "scenes": {key: {"labels": [], "outcome": []} for key in failed},
                "label_calls": {}, "retries": []}
    # Without the loop file, a run again builds the chain from the files of the retries, after their checks.
    state = load_json(path, STATE_KEYS, stop, AGAIN)
    held = state["setting"] if isinstance(state["setting"], dict) else {}
    differ = sorted(key for key in set(setting) | set(held) if setting.get(key) != held.get(key))
    if state["format"] != FORMAT or differ:
        stop(f"The loop file {path} holds another loop: {', '.join(differ) or 'the format'} differs. Nothing ran. "
             "Give another loop name for other arguments.")
    formed = (isinstance(state["scenes"], dict) and isinstance(state["label_calls"], dict) and isinstance(state["retries"], list)
              and all(chain_ok(scene) for scene in state["scenes"].values()))
    if not formed:
        stop(f"The loop file {path} does not have the form that the loop writes. Nothing ran. Remove this file, then {AGAIN}.")
    if sorted(state["scenes"]) != sorted(failed):
        stop(f"The loop file {path} holds other failed scenes than the baseline record. Nothing ran. Give another loop name.")
    return state


@contextlib.contextmanager
def lock(path: str):
    """Refuse a second run of the same loop at the same time: two runs put two jobs on the GPU."""
    try:
        with open(path, "x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        try:
            with open(path) as f:
                owner = f.read().strip() or "unknown"
        except OSError:
            owner = "unknown"
        stop(f"The lock file {path} exists (process {owner}): another run of this loop is active, or one was killed. "
             "Nothing ran. Wait for that run, or remove the lock file when that process does not run.")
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


def check_evaluation(what: str, result_file: str, rules_file: str, want: dict, active: list[str]) -> dict:
    """Return the evaluation of `what` ("retry 1", or a control). Stop when it did not run with these arguments and
    this rule file, or when its penalty was on in other scenes than `active`."""
    remove = f"Remove the evaluation and the record of {what}, then {AGAIN}."
    result = load_json(result_file, ["args", "per_batch_success"], stop, AGAIN)
    held = result["args"] if isinstance(result["args"], dict) else {}
    wrong = [f"{key} is {held.get(key)!r} and not {value!r}" for key, value in want.items() if held.get(key) != value]
    if result.get("rules_sha256") != sha256(rules_file):
        wrong.append("it did not run with the rule file that is on the disk now")
    if wrong:
        stop(f"The evaluation {result_file} is not the evaluation of {what}: {'; '.join(wrong)}. Nothing more ran. {remove} "
             "When the new evaluation differs in the same way, the defaults of scripts/evaluate.py are not the ones of the "
             "baseline: record the baseline again with this code, then start a loop with another name.")
    try:
        counters = result["per_batch_hook_counters"]
        seen = {f"{b}:{row}" for b, batch in enumerate(counters) for row, steps in enumerate(batch["active_steps"]) if steps > 0}
    except (KeyError, TypeError):
        stop(f"The evaluation {result_file} has no counter active_steps of the hook. Nothing more ran. {remove}")
    if seen != set(active):
        stop(f"The evaluation {result_file} had a penalty on in {len(seen)} scenes, and the rule file of {what} "
             f"names {len(active)}; {len(seen ^ set(active))} scenes differ. Nothing more ran. {remove}")
    return result


def check_record(retry: int, record_file: str, record: dict, result: dict, base: dict) -> None:
    """Stop when the record of a retry does not show its evaluation on the scenes of the baseline."""
    remove = f"Remove the record of this retry, then {AGAIN}."
    if record["hook"] != 1 or int(record["first_seed"]) != int(base["first_seed"]) or sorted(record["index"]) != sorted(base["index"]):
        stop(f"The record {record_file} is not a record of retry {retry} on the scenes of the baseline. Nothing more ran. {remove}")
    try:
        shown = {f"{b}:{row}": bool(value) for b, batch in enumerate(result["per_batch_success"]) for row, value in enumerate(batch)}
    except TypeError:
        shown = {}
    other = [key for key, i in record["index"].items() if shown.get(key) is not bool(record["success"][i])]
    if other:
        stop(f"The record {record_file} does not show the evaluation of retry {retry}: {len(other)} scenes have another "
             f"outcome (the first is {other[0]}). Nothing more ran. {remove}")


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
            rules_file = os.path.join(results, rules_name)
            write_rules(rules_file, rule_entries(scenes, active, retry, order))
            result_file = os.path.join(results, eval_name + ".json")
            record_file = os.path.join(results, f"scenes_loop_{name}_r{retry}.npz")
            if not (os.path.exists(result_file) and os.path.exists(record_file)):
                log(f"retry {retry}: {len(active)} scenes with a penalty")
                attempt_fn(retry, os.path.join("results", rules_name), eval_name)
            want = {**setting["eval_args"], "rules": os.path.join("results", rules_name)}
            result = check_evaluation(f"retry {retry}", result_file, rules_file, want, active)
            record = record_of(retry)[1]
            check_record(retry, record_file, record, result, base)
            # The identity on the real run: a scene repeats the attempt whose penalties it has.
            on = set(active)
            copies = [key for key in active if is_copy(scenes[key], retry, order)]
            moved = differing(record, base, [key for key in base["index"] if key not in on])
            drift = differing(record, record_of(retry - 1)[1], copies)
            if moved or drift:
                stop(f"In retry {retry}, {len(moved)} scenes with no penalty have another outcome or length than in the baseline, "
                     f"and {len(drift)} scenes with the penalties of the attempt before have another outcome or length than "
                     f"in that attempt (the first is {(moved + drift)[0]}). Nothing more ran. {NOT_THE_BASELINE}")
            for key in active:
                scenes[key]["outcome"].append(bool(record["success"][record["index"][key]]))
            state["retries"].append({
                "retry": retry, "active": len(active), "copies": len(copies),
                "fixed": sum(scenes[key]["outcome"][-1] for key in active),
                "steps_of_active": int(sum(int(record["length"][record["index"][key]]) for key in active)),
                "commit": record["commit"]})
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


def part_of(source, part: list[str]):
    """Return a label source that gives the labels of `part` only. A scene with no label of the part has no label."""
    def labels(path, indices):
        return {i: [label for label in found if label in part] for i, found in source(path, indices).items()}
    return labels


def rule_of(args: dict) -> str:
    for rule, (_, _, held) in RULES.items():
        if all(args.get(key) == value for key, value in held.items()):
            return rule
    stop(f"The saved evaluation has the arguments depth {args.get('depth')!r}, policy {args.get('policy')!r}, and scorer "
         f"{args.get('scorer')!r}. They name no rule of {', '.join(RULES)}. Nothing ran.")


def hook_flags(hook: dict, source: str = "model") -> list[str]:
    value_key = VALUE_OF[hook["weight_form"]]
    flags = ["--hook", "--source", source, *(["--motion", hook["motion"]] if source == "model" else []),
             "--lookahead", str(hook["lookahead"]), "--weight-form", hook["weight_form"], "--" + value_key, str(hook[value_key])]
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
                     f"Nothing more ran. After the fix, {AGAIN}.")
    return attempt


def hook_values(a) -> dict:
    """Return the hook arguments of the command line. Stop on a value that the hook refuses."""
    value_key = VALUE_OF[a.weight_form]
    value = getattr(a, value_key)
    if value is None or not math.isfinite(value) or value < 0:
        stop(f"The weight form {a.weight_form} needs --{value_key} with a finite value of 0 or more, got {value!r}. "
             "Nothing ran. This value has no default.")
    unused = [key for key in VALUE_OF.values() if key != value_key and getattr(a, key) is not None]
    if unused:
        stop(f"The weight form {a.weight_form} does not read --{', --'.join(unused)}. Nothing ran. Leave it out.")
    return {"motion": a.motion, "lookahead": a.lookahead, "weight_form": a.weight_form, value_key: value,
            "extra_candidates": a.extra_candidates}


def baseline_args(folder: str) -> dict:
    """Return the arguments of the baseline evaluation of the loop scenes. Stop when it is not such an evaluation."""
    base_eval = os.path.join(folder, "results", f"eval_{SET}.json")
    if not os.path.exists(base_eval):
        stop(f"The file {base_eval} does not exist. Nothing ran. Make the {SET} scenes with rule_scenes.py first.")
    args = load_json(base_eval, ["args"], stop, "make it again with rule_scenes.py")["args"]
    first = SCENE_SETS[SET].start
    lost = [key for key in ("ckpt", "envs", "batches", "seed", *RULE_ARGS) if not isinstance(args, dict) or key not in args]
    if lost or args.get("hook") or args.get("action_seed") is not None or args["seed"] != first:
        stop(f"The file {base_eval} is not a baseline evaluation of the {SET} scenes (seed {first}, no hook, each argument "
             f"of the action rule{'; it has no ' + ', '.join(lost) if lost else ''}). Nothing ran. Make it again with rule_scenes.py.")
    if args["gate"] > 0:
        stop(f"The baseline evaluation {base_eval} has a gate of {args['gate']}, and the hook refuses a gate above 0. Nothing ran.")
    if not os.path.exists(os.path.join(folder, args["ckpt"])):
        stop(f"The checkpoint {args['ckpt']} of {base_eval} is not in the body folder {folder}. Nothing ran. "
             "Give the body folder that holds the checkpoint of the baseline.")
    return args


def need_motion(a) -> None:
    """Stop when --motion is not a file below the body folder."""
    if a.motion is None:
        stop("The source model needs --motion. Nothing ran. Give the motion file, relative to the body folder.")
    if os.path.isabs(a.motion) or not os.path.isfile(os.path.join(a.folder, a.motion)):
        stop(f"The motion file {a.motion} is not a file below the body folder {a.folder}. Nothing ran. Give its path "
             "relative to the body folder. Make it with readout.py <body folder> <out.json> --eval eval_development.")


def body_setting(a) -> tuple:
    """Check the hook values and the body folder. Return the hook values, the Python, the settings of the run,
    the arguments of the baseline evaluation, and the action rule."""
    hook = hook_values(a)
    python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment. Nothing ran.")
    env_file = os.path.join(a.folder, "run.env")
    if not os.path.exists(env_file):
        stop(f"The file {env_file} does not exist. Nothing ran. Give a body folder of first_run.sh.")
    settings = read_run_env(env_file)
    args = baseline_args(a.folder)
    rule = rule_of(args)
    if rule not in ("sample", "mean") and a.extra_candidates is not None:
        stop(f"--extra-candidates is for the rules sample and mean, and this body acts with {rule}. Nothing ran. Leave it out.")
    if rule in ("sample", "mean") and a.extra_candidates is None:
        stop(f"This body acts with the rule {rule}, which needs --extra-candidates. Nothing ran. This value has no default.")
    return hook, python, settings, args, rule


def prepare(a) -> tuple:
    """Check the arguments and the body folder. Return what run_loop needs."""
    if not re.fullmatch(r"[a-z0-9_]+", a.name):
        stop(f"The loop name is {a.name!r}. Nothing ran. Use small letters, digits, and the underscore.")
    if a.retries < 1:
        stop(f"--retries is {a.retries}. Nothing ran. Give 1 or more.")
    hook, python, settings, args, rule = body_setting(a)
    need_motion(a)
    make_source, order = SOURCES[a.labels]
    label_fn = make_source(TASK)
    if a.only:
        unknown = [label for label in a.only if label not in order]
        if unknown:
            stop(f"--only names {', '.join(unknown)}, and the label source {a.labels} has {', '.join(order)}. Nothing ran. "
                 "Give labels of that list.")
        order = [label for label in order if label in a.only]
        label_fn = part_of(label_fn, order)
    penalties = planner_hook.penalties_of(TASK)
    missing = [label for label in order if label not in penalties]
    if missing:
        stop(f"The labels {', '.join(missing)} have no penalty: penalties_of({TASK!r}) of jev/workshop/hook.py holds "
             f"{sorted(penalties)}. Nothing ran. Write one penalty for each label of the task card first "
             "(jev/LABELS.md decision 10).")
    eval_args = {"seed": args["seed"], "envs": args["envs"], "batches": args["batches"], "ckpt": args["ckpt"], "wm": "trained",
                 **{key: args[key] for key in RULE_ARGS}, "hook": True, "source": "model", **hook}
    setting = {"body": settings.get("QWM_BODY"), "task": TASK, "scene_set": SET, "first_seed": args["seed"], "rule": rule,
               "ckpt_sha256": sha256(os.path.join(a.folder, args["ckpt"])),
               "motion_sha256": sha256(os.path.join(a.folder, a.motion)), "labels": a.labels, "label_order": order,
               "retries": a.retries, "eval_args": eval_args}
    return setting, order, label_fn, real_attempt(a.folder, settings, args, rule, hook, python)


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
    p.add_argument("--only", nargs="+", default=None, metavar="LABEL",
                   help="use this part of the label list; a scene with no label of the part has no label")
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
