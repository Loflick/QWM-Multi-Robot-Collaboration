"""Write the page of clips that two persons watch to write notes on failures.

Usage: notes_page.py <page folder> <clips for each body> <scenes file> [<scenes file> ...]
This is step 2 of jev/LABELS.md section 10.3. Each scenes file is the record of record_scenes.py
for one body. The page folder gets README.md, notes_template.md, and for each body one animation
of a solved scene and the animations of its first failed scenes in scene order. No person and no
test of the outcome picks the clips, and the page gives no reading of a failure, so that the notes
of a person are their own.
The script stops and writes nothing when the page folder holds a file that the new page does not
write. A file notes_<name>.md of a person can stay.
The pictures are plots of the state of the world. They are not the camera of jev/LABELS.md.
"""
import os
import sys

import numpy as np

from failure_page import load_record, rule_text, save_animation

BODY_TEXT = {
    "omni": "It moves in each direction. It grips a crate at any side.",
    "diff": "It has two wheels and turns on the spot. It grips a crate at its front.",
    "car": "It steers with a turn radius and it can reverse. It tows a crate behind it on a link.",
    "reach": "It has two wheels and it is slow. It grips a crate at the end of an arm, 1.2 m ahead. The arm passes above a wall.",
    "fork": "It steers with a turn radius and it can reverse. It grips a crate at its front.",
}
PER_ROW = 3


def stop(message):
    sys.exit(f"notes_page.py: {message} No page is written.")


def pick(d, clips):
    """Return the clips of one body: (id, scene index, file name). The first is a solved scene."""
    body = str(d["body"])
    failed = [int(i) for i in np.flatnonzero(~d["success"])[:clips]]
    solved = [int(i) for i in np.flatnonzero(d["success"])[:1]]
    picked = [(f"{body}-solved", i, f"{body}_solved.gif") for i in solved]
    return picked + [(f"{body}-{n:02d}", i, f"{body}_{n:02d}.gif") for n, i in enumerate(failed, start=1)]


def body_section(d, picked):
    body, total, bad = str(d["body"]), len(d["success"]), int((~d["success"]).sum())
    failed = [p for p in picked if not p[0].endswith("-solved")]
    out = [f"### `{body}`", ""]
    if body in BODY_TEXT:
        out += [BODY_TEXT[body], ""]
    out += [f"{bad:,} of {total:,} scenes failed ({100 * bad / total:.1f} percent). The robot acts with {rule_text(d)}.",
            f"The clips are the first {len(failed)} failed scenes in scene order.", ""]
    for name, i, file in picked:
        if name.endswith("-solved"):
            out += [f"A solved scene, for comparison ({int(d['length'][i])} steps):", "", f"![{name}]({file})", ""]
    for start in range(0, len(failed), PER_ROW):
        row = failed[start:start + PER_ROW]
        out += ["| " + " | ".join(f"**{name}**" for name, _, _ in row) + " |",
                "|" + "---|" * len(row),
                "| " + " | ".join(f"![{name}]({file})" for name, _, file in row) + " |",
                "| " + " | ".join(f"seed {int(d['seed'][i])}, scene {int(d['row'][i])}" for _, i, _ in row) + " |", ""]
    return out


def page(records, picks, clips):
    first = records[0]
    horizon, dt, n = first["robot"].shape[1] - 1, float(first["dt"]), first["crates"].shape[2]
    grey = ((["A grey block is a wall, and the gap in it is the door."] if len(first["walls"]) else [])
            + (["A grey disc is a pillar."] if first["pillars"].shape[1] else []))
    out = [
        f"# Clips for the failure notes: task Deliver, options `{first['opts']}`",
        "",
        "This page is step 2 of the way to the label list (`jev/LABELS.md` section 10.3). Two persons watch",
        "the same clips of failed scenes. Each person writes notes alone. The label list comes later from",
        "both sets of notes.",
        "",
        "## What to do",
        "",
        "1. Work alone. Do not read the notes of the other person before both persons are done.",
        "2. Copy `notes_template.md` to `notes_<your name>.md`. Keep your file on your computer until both",
        "   persons are done. Then commit both files to this folder.",
        "3. Watch each clip. Write in your own words what went wrong. One clip can have more than one fault.",
        "4. Write the step at which it starts to go wrong. Each clip shows its step at the top right.",
        "5. Write \"cannot tell\" when you cannot tell. Do not guess.",
        "6. Use no fixed list of words. A clip repeats without end, so you can watch it again.",
        "",
        "## The task",
        "",
        f"One robot brings each of {n} crates to its own bay. The scene is solved when each crate is in its bay",
        f"and the robot holds no crate. The scene fails when {horizon} steps ({horizon * dt:.0f} s) end before that.",
        "The robot gets a reward only for a solved scene.",
        "",
        "## How to read a clip",
        "",
        "- A ring is a bay. A filled disc is a crate. A crate and its bay have the same colour and the same number.",
        "- The dark disc is the robot. The short dark line is its nose: it shows where the robot points.",
        "- A grey line from the robot to a crate shows that the robot holds that crate.",
        "- The thin light line is the path of the robot in the last 60 steps.",
    ] + [f"- {text}" for text in grey] + [
        "- A clip runs faster than the world. Its last picture stays for a moment before the clip starts again.",
        "",
        "## Clips",
        "",
    ]
    for d, picked in zip(records, picks):
        out += body_section(d, picked)
    out += [
        "## Source",
        "",
        "Each robot is the best checkpoint of a plain training with no labels (`jev/LABELS.md` decision 18).",
        "The scenes are development scenes: no result of a report uses them (`jev/LABELS.md` section 10.4).",
        f"`jev/workshop/notes_page.py` made this page with up to {clips} failed scenes for each body.",
        "",
        "| Body | Commit of the run | Training seed | First seed of the scenes | Scenes |",
        "|---|---|---|---|---|",
    ]
    out += [f"| `{d['body']}` | `{str(d['commit'])[:7]}` | {d['train_seed']} | {int(d['seed'].min())} | {len(d['success']):,} |"
            for d in records]
    return out + [""]


def template(records, picks):
    out = ["# Notes on the failed scenes", "", "Name:", "", "Date:", "",
           "Write what went wrong in your own words. \"From step\" is the step at which it starts to go wrong.", ""]
    for d, picked in zip(records, picks):
        out += [f"## `{d['body']}`", "", "| Clip | What went wrong | From step | Sure (yes, partly, no) |", "|---|---|---|---|"]
        out += [f"| {name} | | | |" for name, _, _ in picked if not name.endswith("-solved")]
        out += [""]
    return out


def main():
    if len(sys.argv) < 4 or not sys.argv[2].isdigit() or int(sys.argv[2]) < 1:
        sys.exit("Usage: notes_page.py <page folder> <clips for each body> <scenes file> [<scenes file> ...]")
    folder, clips, sources = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    records = [load_record(source, "notes_page.py") for source in sources]
    bodies = [str(d["body"]) for d in records]
    if len(set(bodies)) != len(bodies):
        stop(f"Two records hold the same body ({', '.join(bodies)}). Give one record for each body.")
    if len({(str(d["opts"]), d["robot"].shape[1], d["crates"].shape[2]) for d in records}) != 1:
        stop("The records have different options of the world. Give records of one task and one layout.")
    for d in records:
        if d["success"].all():
            stop(f"The record of {d['body']} has no failed scene. Leave this body out.")
    picks = [pick(d, clips) for d in records]
    files = {file for picked in picks for _, _, file in picked}
    present = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    stale = sorted(f for f in present - files - {"README.md", "notes_template.md"}
                   if not (f.startswith("notes_") and f.endswith(".md")))
    if stale:
        stop(f"The folder {folder} holds {', '.join(stale)}, and the new page does not write these files. "
             "Remove them or give an empty folder.")
    os.makedirs(folder, exist_ok=True)
    for d, picked in zip(records, picks):
        for name, i, file in picked:
            # Three clips are side by side on the page, so a clip is small. It shows 32 steps in a second.
            save_animation(d, i, name, os.path.join(folder, file), inches=(3.3, 3.6), fps=8, every=4)
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write("\n".join(page(records, picks, clips)))
    with open(os.path.join(folder, "notes_template.md"), "w") as f:
        f.write("\n".join(template(records, picks)))
    print(f"wrote {folder}/README.md, notes_template.md, and {len(files)} animations")


if __name__ == "__main__":
    main()
