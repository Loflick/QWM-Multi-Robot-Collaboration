"""Measure the best checkpoint of each body with four action rules, and select one rule for each body.

Usage: QWM_PYTHON=<python of the QWM environment> action_rules.py <run folder> <output file> [body ...]
The run folder is the WS_OUT of first_run.sh. With no body, the script takes each body folder that
holds a checkpoint. The rules:
  mean           the mean action of the policy (first_run.sh wrote results/eval_depth-1.json)
  sample         an action sampled from the policy
  search_random  the search at depth 2, a random pick between the same candidates
  search_critic  the search at depth 2, the critic picks (first_run.sh wrote results/eval_depth2.json)
The scenes are those of results/eval_depth2.json: the EVAL_SEED of first_run.sh. The script runs the
evaluations that have no result file, with the size and the seed of that file, and writes one small
file with the success of each rule. It needs the GPU. Run it when no training runs.
The selected rule of a body is the rule with the highest success. With equal success the rule that
is earlier in the list above is selected, because it costs less. The script selects a rule only
when the scenes are those of the rule selection (jev/LABELS.md section 10.4). On other scenes, for
example those of the report, it writes the success of each rule and selects nothing.
The script stops when a result file does not hold the rule, the scenes, and the checkpoint that it
expects, or when a result file is older than the checkpoint.
"""
import glob
import json
import os
import subprocess
import sys

from first_run_summary import BODIES, load_json, read_run_env, scene_set

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# rule: (result file, arguments of scripts/evaluate.py, the arguments that a result file of the
# rule holds). The order is the order of a tie.
RULES = {
    "mean": ("eval_depth-1.json", ["--depth", "-1"], {"depth": -1, "policy": "mean"}),
    "sample": ("eval_sample.json", ["--depth", "-1", "--policy", "sample"], {"depth": -1, "policy": "sample"}),
    "search_random": ("eval_depth2_random.json", ["--depth", "2", "--scorer", "random"], {"depth": 2, "scorer": "random"}),
    "search_critic": ("eval_depth2.json", ["--depth", "2"], {"depth": 2, "scorer": "q"}),
}
KEEP = ["success", "success_se", "length_on_success"]


def stop(message):
    sys.exit(f"action_rules.py: {message} No summary is written.")


def run_rule(folder, settings, rule, name, args, seed, python, stop=stop, extra=()):
    """Evaluate the body of `folder` with one rule on the scenes from `seed`. Return the result path.

    `args` holds the checkpoint and the size of a saved evaluation. An evaluation whose result file
    exists does not run again. `extra` holds more arguments of scripts/evaluate.py, for a retry with
    the planner hook."""
    path = os.path.join(folder, "results", name)
    if os.path.exists(path):
        return path
    log = os.path.join(folder, "results", "logs", name.replace(".json", ".log"))
    command = [python, os.path.join(ROOT, "scripts", "evaluate.py"), "--ckpt", args["ckpt"], "--envs", str(args["envs"]),
               "--batches", str(args["batches"]), "--seed", str(seed), "--out", os.path.join("results", name), *RULES[rule][1], *extra]
    env = {**os.environ, "PYTHONPATH": ROOT, **{k: settings.get(k, "") for k in ("QWM_SIM", "QWM_BODY", "QWM_WS_OPTS")}}
    print(f"{os.path.basename(folder)}: evaluate with the rule {rule} on the scenes from seed {seed}", flush=True)
    with open(log, "w") as out:
        done = subprocess.run(command, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT)
    if done.returncode != 0:
        stop(f"The evaluation with the rule {rule} failed for {folder}. See {log}.")
    return path


def check_result(path, folder, result, args, seed, rule, stop=stop, action_seed=None):
    """Stop when a result file is not the evaluation of this rule, on these scenes, with the
    checkpoint of this run. `action_seed` is set for a plain second try only (second_try.py)."""
    held = result["args"]
    want = {"seed": seed, "envs": args["envs"], "batches": args["batches"], "ckpt": args["ckpt"], "wm": "trained",
            "action_seed": action_seed, **RULES[rule][2]}
    wrong = [f"{key} is {held.get(key)!r} and not {value!r}" for key, value in want.items() if held.get(key) != value]
    if held.get("hook"):
        wrong.append("the run had the planner hook on, so it is not a baseline")
    ckpt = os.path.join(folder, args["ckpt"])
    if os.path.exists(ckpt) and os.path.getmtime(path) < os.path.getmtime(ckpt):
        wrong.append("the file is older than the checkpoint")
    if wrong:
        stop(f"The file {path} is not the evaluation with the rule {rule} that this script expects: {'; '.join(wrong)}. "
             "Remove this file, then run the script again.")


def read_settings(folder, stop=stop):
    """Return the settings of a body folder and its saved evaluation."""
    env_file = os.path.join(folder, "run.env")
    if not os.path.exists(env_file):
        stop(f"The file {env_file} does not exist. Give a run folder of first_run.sh.")
    saved_file = os.path.join(folder, "results", "eval_depth2.json")
    if not os.path.exists(saved_file):
        stop(f"The file {saved_file} does not exist. Run first_run.sh for this body first.")
    return read_run_env(env_file), load_json(saved_file, ["args", "envs", "batches"], stop)


def measure(folder, python):
    """Return the row of one body. Run each evaluation that has no result file."""
    settings, saved = read_settings(folder)
    args = saved["args"]
    row = {"settings": settings, "seed": args["seed"], "scenes": int(saved["envs"] * saved["batches"]), "rules": {}}
    for rule, (name, _, _) in RULES.items():
        path = run_rule(folder, settings, rule, name, args, args["seed"], python)
        result = load_json(path, KEEP + ["envs", "batches", "args"], stop, "run the script again")
        check_result(path, folder, result, args, args["seed"], rule)
        if int(result["envs"] * result["batches"]) != row["scenes"]:
            stop(f"The file {path} holds {int(result['envs'] * result['batches'])} scenes and the saved evaluation "
                 f"{row['scenes']}. Remove this file, then run the script again.")
        row["rules"][rule] = {k: (None if k == "length_on_success" and result["success"] == 0 else round(result[k], 5)) for k in KEEP}
    row["scene_set"] = scene_set(args["seed"], args["batches"])
    # A rule is selected on the scenes of the rule selection only. max returns the first rule of a tie.
    row["selected"] = max(RULES, key=lambda rule: row["rules"][rule]["success"]) if row["scene_set"] == "rule selection" else None
    return row


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: QWM_PYTHON=<python> action_rules.py <run folder> <output file> [body ...]")
    python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment.")
    run_dir, out_path, bodies = sys.argv[1], sys.argv[2], sys.argv[3:]
    if not os.path.isdir(run_dir):
        stop(f"The run folder {run_dir} does not exist. Give the WS_OUT of first_run.sh.")
    unknown = [b for b in bodies if b not in BODIES]
    if unknown:
        stop(f"Unknown body {', '.join(unknown)}. Use {', '.join(BODIES)}.")
    folders = {}
    for body in bodies or BODIES:
        found = sorted(glob.glob(os.path.join(run_dir, f"{body}_s*")))
        found = [f for f in found if os.path.exists(os.path.join(f, "checkpoints", "belief_best.pt"))]
        if len(found) > 1 or (bodies and not found):
            stop(f"Expected one folder {body}_s<seed> with a checkpoint in {run_dir}, found {len(found)}.")
        if found:
            folders[body] = found[0]
    if not folders:
        stop(f"The run folder {run_dir} holds no body folder with a checkpoint.")
    summary = {"bodies": {body: measure(folder, python) for body, folder in folders.items()}}
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)
    for body, row in summary["bodies"].items():
        print(f"{body:6s} " + "  ".join(f"{rule} {r['success']:.4f} +- {r['success_se']:.4f}" for rule, r in row["rules"].items())
              + (f"  selected: {row['selected']}" if row["selected"] else
                 f"  no rule selected: the scenes from seed {row['seed']} are not the scenes of the rule selection"))


if __name__ == "__main__":
    main()
