"""Measure the best checkpoint of each body with four action rules, on the scenes of the report.

Usage: QWM_PYTHON=<python of the QWM environment> action_rules.py <run folder> <output file> [body ...]
The run folder is the WS_OUT of first_run.sh. With no body, the script takes each body folder that
holds a checkpoint. The rules:
  mean           the mean action of the policy (first_run.sh wrote results/eval_depth-1.json)
  sample         an action sampled from the policy
  search_critic  the search at depth 2, the critic picks (first_run.sh wrote results/eval_depth2.json)
  search_random  the search at depth 2, a random pick between the same candidates
The script runs the two evaluations that first_run.sh does not run, with the size and the seed of
the saved evaluation, and writes one small file with the success of each rule. An evaluation whose
result file exists does not run again. It needs the GPU. Run it when no training runs.
"""
import glob
import json
import os
import subprocess
import sys

from first_run_summary import BODIES, load_json, read_run_env

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# rule: (result file, extra arguments of scripts/evaluate.py; None when first_run.sh wrote the file)
RULES = {
    "mean": ("eval_depth-1.json", None),
    "sample": ("eval_sample.json", ["--depth", "-1", "--policy", "sample"]),
    "search_critic": ("eval_depth2.json", None),
    "search_random": ("eval_depth2_random.json", ["--depth", "2", "--scorer", "random"]),
}
KEEP = ["success", "success_se", "length_on_success"]


def stop(message):
    sys.exit(f"action_rules.py: {message} No summary is written.")


def measure(folder, python):
    """Return the row of one body. Run each evaluation that has no result file."""
    env_file = os.path.join(folder, "run.env")
    if not os.path.exists(env_file):
        stop(f"The file {env_file} does not exist. Give a run folder of first_run.sh.")
    settings = read_run_env(env_file)
    saved = load_json(os.path.join(folder, "results", "eval_depth2.json"), ["args", "envs", "batches"])
    args = saved["args"]
    row = {"settings": settings, "scenes": int(saved["envs"] * saved["batches"]), "rules": {}}
    for rule, (name, extra) in RULES.items():
        path = os.path.join(folder, "results", name)
        if not os.path.exists(path):
            if extra is None:
                stop(f"The file {path} does not exist. Run first_run.sh for this body first.")
            log = os.path.join(folder, "results", "logs", name.replace(".json", ".log"))
            command = [python, os.path.join(ROOT, "scripts", "evaluate.py"), "--ckpt", args["ckpt"], "--envs", str(args["envs"]),
                       "--batches", str(args["batches"]), "--seed", str(args["seed"]), "--out", os.path.join("results", name), *extra]
            env = {**os.environ, "PYTHONPATH": ROOT, **{k: settings.get(k, "") for k in ("QWM_SIM", "QWM_BODY", "QWM_WS_OPTS")}}
            print(f"{os.path.basename(folder)}: evaluate with the rule {rule}", flush=True)
            with open(log, "w") as out:
                done = subprocess.run(command, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT)
            if done.returncode != 0:
                stop(f"The evaluation with the rule {rule} failed for {folder}. See {log}.")
        result = load_json(path, KEEP + ["envs", "batches"])
        if int(result["envs"] * result["batches"]) != row["scenes"]:
            stop(f"The file {path} holds {int(result['envs'] * result['batches'])} scenes and the saved evaluation "
                 f"{row['scenes']}. Remove this file, then run the script again.")
        row["rules"][rule] = {k: (None if k == "length_on_success" and result["success"] == 0 else round(result[k], 5)) for k in KEEP}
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
        print(f"{body:6s} " + "  ".join(f"{rule} {r['success']:.4f} +- {r['success_se']:.4f}" for rule, r in row["rules"].items()))


if __name__ == "__main__":
    main()
