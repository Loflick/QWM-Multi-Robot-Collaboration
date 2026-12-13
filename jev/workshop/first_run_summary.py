"""Collect the numbers of one workshop run into one small file for the repository.

Usage: first_run_summary.py <run folder> <output file> [body ...]
The run folder is the WS_OUT of first_run.sh. With no body, the five bodies go into the summary.
The output holds no checkpoint and no path.
"""
import json
import os
import sys

BODIES = ["omni", "diff", "car", "reach", "fork"]
KEEP = ["success", "success_se", "length_on_success", "pos_error", "pos_error_on_success", "ms_per_step"]
# These values are measured on the solved scenes only. With no solved scene they are not measured.
ON_SUCCESS = ["length_on_success", "pos_error_on_success"]
# The bodies of one summary must share these settings, else the rows do not compare.
SHARED = ["commit", "QWM_WS_OPTS", "SEED", "STEPS", "NOISE", "SMOKE", "EVAL_ENVS", "EVAL_BATCHES", "SELECT_SEED"]


# jev/LABELS.md section 10.4: one set of scenes has one use. A set is the seeds of its batches.
SCENE_SETS = {
    "report": range(1000, 1008),
    "checkpoint selection": range(2000, 2002),
    "rule selection": range(3000, 3008),
    "development": range(4000, 4008),
    "agreement": range(5000, 5008),
    "read-out training": range(6000, 6001),
    "read-out test": range(7000, 7001),
}


def scene_set(first_seed, batches):
    """Return the name of the set that holds each seed of an evaluation, or None."""
    for name, seeds in SCENE_SETS.items():
        if batches >= 1 and first_seed in seeds and first_seed + batches - 1 in seeds:
            return name
    return None


def stop(message):
    sys.exit(f"first_run_summary.py: {message} No summary is written.")


def read_run_env(path):
    """Return the settings and the commit that first_run.sh wrote for one body."""
    settings = {}
    with open(path) as f:
        for line in f:
            if line.startswith("commit "):
                words = line.split()
                settings["commit"] = " ".join([words[1][:7], *words[2:]])  # "dirty" stays
                continue
            for word in line.split():
                if "=" in word:
                    key, value = word.split("=", 1)
                    settings[key] = value
    return settings


def load_json(path, keys, stop=stop, remake="run first_run.sh for this body again"):
    """Return the JSON object in path. Stop when the file is empty, broken, or has no key of keys.

    `stop` is the stop function of the calling script, and `remake` says how to make the file again."""
    try:
        with open(path) as f:
            data = json.load(f)
        lost = [k for k in keys if k not in data]
    except (OSError, ValueError, TypeError) as err:
        stop(f"Cannot read {path}: {err}. Remove this file, then {remake}.")
    if lost:
        stop(f"The file {path} has no {', '.join(lost)}. Remove this file, then {remake}.")
    return data


def summarize_body(folder, settings):
    res = os.path.join(folder, "results")
    # The smoke mode of first_run.sh writes its files with the suffix _smoke.
    suffix = "_smoke" if settings.get("SMOKE") == "1" else ""
    offline_file, train_log = f"offline{suffix}.json", f"train_belief{suffix}.jsonl"
    needed = [offline_file, "eval_depth2.json", "eval_depth-1.json", train_log]
    missing = [name for name in needed if not os.path.exists(os.path.join(res, name))]
    if missing:
        stop(f"The folder {res} has no {', '.join(missing)}. Run first_run.sh for this body to make the missing files.")
    prior = ("transitions", "episodes", "success_rate")
    offline = load_json(os.path.join(res, offline_file), prior)
    row = {"prior_data": {k: offline[k] for k in prior}}
    for name, key in (("eval_depth2.json", "search_depth_2"), ("eval_depth-1.json", "no_search")):
        ev = load_json(os.path.join(res, name), KEEP + ["envs", "batches", "per_batch_success"])
        row[key] = {k: round(ev[k], 5) for k in KEEP}
        if ev["success"] == 0:
            row[key].update({k: None for k in ON_SUCCESS})
        row[key]["scenes"] = int(ev["envs"] * ev["batches"])
        row[key]["per_batch_success"] = [round(sum(v) / len(v), 5) for v in ev["per_batch_success"]]
    row["training_evaluations"] = []
    path = os.path.join(res, train_log)
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as err:
                stop(f"Line {n} of {path} is not valid JSON ({err}). Check the training log of this body.")
            if rec.get("eval_success") is not None:
                row["training_evaluations"].append([rec["step"], round(rec["eval_success"], 5)])
    return row


def check_shared(summary):
    first, *rest = summary["bodies"].items()
    for body, row in rest:
        for key in SHARED:
            a, b = first[1]["settings"].get(key), row["settings"].get(key)
            if a != b:
                stop(f"The bodies {first[0]} and {body} have other values of {key}: {a!r} and {b!r}. "
                     "Give a run folder in which each body ran with the same commit and settings.")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    run_dir, out_path, bodies = sys.argv[1], sys.argv[2], sys.argv[3:] or BODIES
    unknown = [b for b in bodies if b not in BODIES]
    if unknown:
        stop(f"Unknown body {', '.join(unknown)}. Use {', '.join(BODIES)}.")
    if not os.path.isdir(run_dir):
        stop(f"The run folder {run_dir} does not exist. Give the WS_OUT of first_run.sh.")
    summary = {"bodies": {}}
    for body in bodies:
        folders = sorted(f for f in os.listdir(run_dir) if f.startswith(body + "_s"))
        if len(folders) != 1:
            stop(f"Expected one folder {body}_s<seed> in {run_dir}, found {len(folders)}. "
                 "Give a run folder with one seed, or give the bodies that ran.")
        folder = os.path.join(run_dir, folders[0])
        env_file = os.path.join(folder, "run.env")
        if not os.path.exists(env_file):
            stop(f"The file {env_file} does not exist. Run first_run.sh for this body, or give the bodies that ran.")
        settings = read_run_env(env_file)
        summary["bodies"][body] = {"settings": settings, **summarize_body(folder, settings)}
    check_shared(summary)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)
    for body, row in summary["bodies"].items():
        d2, d0 = row["search_depth_2"], row["no_search"]
        print(f"{body:6s} prior data {row['prior_data']['success_rate']:.3f}  "
              f"search {d2['success']:.4f} +- {d2['success_se']:.4f}  "
              f"no search {d0['success']:.4f} +- {d0['success_se']:.4f}")


if __name__ == "__main__":
    main()
