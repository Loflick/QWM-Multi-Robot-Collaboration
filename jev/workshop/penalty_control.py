"""A control of a penalty: one evaluation with the penalty on in a set of scenes, against the baseline.

Usage: QWM_PYTHON=<python of the QWM environment> penalty_control.py <body folder> <name>
           (--all <penalty> | --rules <rule file>) --source {model,sim} [--motion <file>]
           --lookahead {1,2} --weight-form {fixed,filter,rank} [--weight w | --reject r | --tol t]
           [--extra-candidates n] [--split <label>]

The body folder is a body folder of retry_loop.py. --all switches the penalty on in each development
scene. --rules takes a rule file that exists, for example the rule file of a retry of a loop; its
path is relative to the body folder. --source sim reads the true poses of the simulator (control C
of jev/LABELS.md decision 19), and --source model needs --motion. The counts split the failed scenes
by a label of the written tests: the label of --split, else the penalties of each scene.

The script writes results/eval_control_<name>.json and results/control_<name>.json, and with --all
the rule file results/control_<name>_rules.json. It makes no record and changes no loop. An
evaluation that exists does not run again; the counts are made again from it. The evaluation
needs the GPU. Run the script when no training runs.

The script stops when a scene with no penalty has another outcome than in the baseline. With --all
no scene is without the penalty, so this check does not apply. Run a control with --rules with the
same code on the same device beside it.
jev/design/STUCK_PILOT.md section 6 says what each control answers.
"""
import argparse
import os
import re
import sys

# retry_loop puts the code of this checkout first on the path, before an installed copy.
from retry_loop import (AGAIN, SET, SOURCES, VALUE_OF, LoopError, body_setting, check_evaluation, hook_flags, need_motion,
                        pair, read_record, stop, tests_source, write_json, write_rules)

from action_rules import run_rule  # noqa: E402
from penalty_summary import GROUPS  # noqa: E402

import jev.workshop.hook as planner_hook  # noqa: E402
from jev.workshop.motion import RULE_ARGS, TASK, Refusal  # noqa: E402


def rules_of(a, args: dict) -> tuple[str, dict]:
    """Return the path of the rule file, relative to the body folder, and its content. --all writes the file."""
    penalties = planner_hook.penalties_of(TASK)
    if a.all is None:
        path = os.path.join(a.folder, a.rules)
        if os.path.isabs(a.rules) or not os.path.isfile(path):
            stop(f"The rule file {a.rules} is not a file below the body folder {a.folder}. Nothing ran. Give its path "
                 "relative to the body folder.")
        try:
            return a.rules, {"active": planner_hook.load_rules(path, penalties, args["batches"])}
        except (OSError, ValueError, Refusal) as err:
            stop(f"Cannot use the rule file {path}: {err} Nothing ran. Give a rule file of the hook.")
    if a.all not in penalties:
        stop(f"--all names {a.all}, and the penalties of the task {TASK} are {sorted(penalties)}. Nothing ran. "
             "Give one of them.")
    rules = {"active": [{"penalty": a.all, "batch": b, "row": r} for b in range(args["batches"]) for r in range(args["envs"])]}
    name = os.path.join("results", f"control_{a.name}_rules.json")
    write_rules(os.path.join(a.folder, name), rules)
    return name, rules


def compare(base: dict, labels: dict, active: dict, success: list, split: str | None = None) -> dict:
    """Return the counts of the control: for each group of scenes with the penalty, how many changed their outcome.

    base is the baseline record, labels the labels of its failed scenes, active the penalties of each
    scene key, and success the outcome of each scene of the evaluation, one list for each batch. A failed
    scene is "with the label" when it has the label `split`, or with no `split` a label of its penalties."""
    groups = {name: {"scenes": 0, "changed": []} for name in GROUPS}
    off_changed = []
    for key, i in sorted(base["index"].items(), key=lambda item: pair(item[0])):
        batch, row = pair(key)
        before, after = bool(base["success"][i]), bool(success[batch][row])
        if key not in active:
            if before != after:
                off_changed.append(key)
            continue
        if before:
            group = GROUPS[2]
        else:
            group = GROUPS[0] if set(labels[i]) & ({split} if split else set(active[key])) else GROUPS[1]
        groups[group]["scenes"] += 1
        if before != after:
            groups[group]["changed"].append(key)
    return {"groups": groups, "off": len(base["index"]) - len(active), "off_changed": off_changed}


def control(a) -> dict:
    if not re.fullmatch(r"[a-z0-9_]+", a.name):
        stop(f"The control name is {a.name!r}. Nothing ran. Use small letters, digits, and the underscore.")
    hook, python, settings, args, rule = body_setting(a)
    labels = SOURCES["tests"][1]
    if a.split is not None and a.split not in labels:
        stop(f"--split names {a.split}, and the written tests have the labels {', '.join(labels)}. Nothing ran. "
             "Give one of them.")
    if a.source == "model":
        need_motion(a)
    elif a.motion is not None:
        stop("--motion is for the source model, and the source is sim. Nothing ran. Leave it out.")
    results = os.path.join(a.folder, "results")
    base_file = os.path.join(results, f"scenes_{SET}.npz")
    base = read_record(base_file)
    if base["hook"] or int(base["first_seed"]) != args["seed"] or base["task"] != TASK:
        stop(f"The record {base_file} is not the baseline record of the {SET} scenes of the task {TASK}. Nothing ran. "
             "Make it with rule_scenes.py.")
    rules_name, rules = rules_of(a, args)
    active = {}
    for entry in rules["active"]:
        active.setdefault(f"{entry['batch']}:{entry['row']}", []).append(entry["penalty"])
    eval_name = f"eval_control_{a.name}.json"
    os.makedirs(os.path.join(results, "logs"), exist_ok=True)
    run_rule(a.folder, settings, rule, eval_name, args, args["seed"], python, stop,
             extra=[*hook_flags(hook, a.source), "--rules", rules_name])
    want = {"seed": args["seed"], "envs": args["envs"], "batches": args["batches"], "ckpt": args["ckpt"], "wm": "trained",
            **{key: args[key] for key in RULE_ARGS}, "hook": True, "source": a.source, **hook, "rules": rules_name}
    result = check_evaluation(f"the control {a.name}", os.path.join(results, eval_name), os.path.join(a.folder, rules_name),
                              want, list(active))
    failed = [i for i in base["index"].values() if not base["success"][i]]
    counts = compare(base, tests_source(TASK)(base_file, failed), active, result["per_batch_success"], a.split)
    if counts["off_changed"]:
        stop(f"{len(counts['off_changed'])} scenes with no penalty have another outcome than in the baseline (the first is "
             f"{counts['off_changed'][0]}). No count was written. The code, the device, or the batch size is not the one "
             "of the baseline: record the baseline again with this code.")
    # label: the one label that splits the failed scenes of this control, when one exists.
    out = {"body": settings.get("QWM_BODY"), "rule": rule, "source": a.source, "rules": rules_name, "label": a.split or a.all,
           "eval_args": want, "counters": {name: int(sum(sum(batch[name]) for batch in result["per_batch_hook_counters"]))
                                           for name in ("active_steps", "changed_steps", "all_rejected")}, **counts}
    write_json(os.path.join(results, f"control_{a.name}.json"), out)
    return out


def report(out: dict) -> str:
    lines = [f"{out['body']}, source {out['source']}: the penalty is on in {sum(g['scenes'] for g in out['groups'].values())} "
             f"scenes and off in {out['off']}"]
    for name, group in out["groups"].items():
        word = "broken" if name == "solved" else "fixed"
        lines.append(f"  {name}: {group['scenes']} scenes, {len(group['changed'])} {word}")
    steps = out["counters"]
    lines.append(f"  steps with the penalty on: {steps['active_steps']}; with another action: {steps['changed_steps']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="One evaluation with a penalty on in a set of scenes, against the baseline.")
    p.add_argument("folder", help="one body folder of first_run.sh")
    p.add_argument("name", help="the name of the control: small letters, digits, and the underscore")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--all", default=None, metavar="PENALTY", help="switch this penalty on in each scene")
    where.add_argument("--rules", default=None, help="a rule file that exists, relative to the body folder")
    p.add_argument("--source", choices=["model", "sim"], required=True)
    p.add_argument("--motion", default=None, help="the motion file, relative to the body folder (source model)")
    p.add_argument("--lookahead", type=int, choices=[1, 2], required=True)
    p.add_argument("--weight-form", choices=sorted(VALUE_OF), required=True)
    p.add_argument("--weight", type=float, default=None, help="the value of the form fixed")
    p.add_argument("--reject", type=float, default=None, help="the value of the form filter")
    p.add_argument("--tol", type=float, default=None, help="the value of the form rank")
    p.add_argument("--extra-candidates", type=int, default=None, help="the rules sample and mean: the count of extra candidates")
    p.add_argument("--split", default=None, metavar="LABEL",
                   help="split the failed scenes by this label of the written tests, and not by the penalties of each scene")
    a = p.parse_args(argv)
    try:
        out = control(a)
    except LoopError as err:
        print(f"penalty_control.py: {err} To continue after the fix, {AGAIN}.", file=sys.stderr)
        return 2
    print(report(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
