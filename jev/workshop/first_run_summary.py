"""Collect the numbers of one workshop run into one small file for the repository.

Usage: first_run_summary.py <run folder> <output file>
The run folder is the WS_OUT of first_run.sh. The output holds no checkpoint and no path.
"""
import json
import os
import sys

BODIES = ["omni", "diff", "car", "dozer", "reach"]
KEEP = ["success", "success_se", "length_on_success", "pos_error", "pos_error_on_success", "ms_per_step"]


def read_run_env(path):
    """Return the settings and the commit that first_run.sh wrote for one body."""
    settings = {}
    for line in open(path):
        for word in line.split():
            if "=" in word:
                key, value = word.split("=", 1)
                settings[key] = value
        if line.startswith("commit "):
            settings["commit"] = line.split()[1][:7]
    return settings


def summarize_body(folder):
    res = os.path.join(folder, "results")
    needed = ["offline.json", "eval_depth2.json", "eval_depth-1.json", "train_belief.jsonl"]
    missing = [name for name in needed if not os.path.exists(os.path.join(res, name))]
    if missing:
        sys.exit(f"The folder {folder} has no {', '.join(missing)}. The run of this body did not end. "
                 "No summary is written. Run first_run.sh for this body again.")
    offline = json.load(open(os.path.join(res, "offline.json")))
    row = {"prior_data": {k: offline[k] for k in ("transitions", "episodes", "success_rate")}}
    for name, key in (("eval_depth2.json", "search_depth_2"), ("eval_depth-1.json", "no_search")):
        ev = json.load(open(os.path.join(res, name)))
        row[key] = {k: round(ev[k], 5) for k in KEEP}
        row[key]["scenes"] = int(ev["envs"] * ev["batches"])
        row[key]["per_batch_success"] = [round(sum(v) / len(v), 5) for v in ev["per_batch_success"]]
    row["training_evaluations"] = []
    for line in open(os.path.join(res, "train_belief.jsonl")):
        if line.strip():
            rec = json.loads(line)
            if rec.get("eval_success") is not None:
                row["training_evaluations"].append([rec["step"], round(rec["eval_success"], 5)])
    return row


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run_dir, out_path = sys.argv[1], sys.argv[2]
    summary = {"bodies": {}}
    for body in BODIES:
        folders = sorted(f for f in os.listdir(run_dir) if f.startswith(body + "_s"))
        if len(folders) != 1:
            sys.exit(f"Expected one folder {body}_s<seed> in the run folder, found {len(folders)}. "
                     "No summary is written. Give a run folder with one seed.")
        folder = os.path.join(run_dir, folders[0])
        settings = read_run_env(os.path.join(folder, "run.env"))
        summary["bodies"][body] = {"settings": settings, **summarize_body(folder)}
    json.dump(summary, open(out_path, "w"), indent=1)
    for body, row in summary["bodies"].items():
        d2, d0 = row["search_depth_2"], row["no_search"]
        print(f"{body:6s} prior data {row['prior_data']['success_rate']:.3f}  "
              f"search {d2['success']:.4f} +- {d2['success_se']:.4f}  "
              f"no search {d0['success']:.4f} +- {d0['success_se']:.4f}")


if __name__ == "__main__":
    main()
