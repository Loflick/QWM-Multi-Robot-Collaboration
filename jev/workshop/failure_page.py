"""Draw the failed scenes of one recorded evaluation and write a page that GitHub shows.

Usage: failure_page.py <scenes file of record_scenes.py> <page folder>
The page folder gets README.md, one sheet of traces (PNG), and animations (GIF). The script picks
the scenes by a fixed rule, not by their look: the sheet holds the first failed scenes in scene
order, and the animations are the first failed scenes for each count of crates in the bay (from 0
to all) and the first failed scenes in which the robot holds no crate at the end.
The script stops and writes nothing when the page folder holds a file that the new page does not write.
The pictures are plots of the state of the world. They are not the camera of jev/LABELS.md.
"""
import os
import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# Three hues in a fixed order, one for each crate. A palette check for the white surface passed
# for these three; each crate also carries its number, so the colour is not the only sign.
CRATE = ("#257de0", "#f47230", "#00b894")
INK, INK2, EDGE, STATIC = "#191919", "#666666", "#c2c2c2", "#8a8a8a"
SHEET, PER_COUNT, LAST, NEAR_M, STAY_M, BESIDE_M = 12, 2, 50, 0.6, 1.0, 1.0
KEYS = ("robot", "crates", "held", "bays", "pillars", "length", "success", "seed", "row", "saved_success", "walls",
        "body", "depth", "policy", "scorer", "opts", "commit", "train_seed", "arena_half", "crate_radius", "bay_tol",
        "pillar_radius", "body_radius", "body_reach", "body_handle")


def load_record(source, script):
    """Return the record of record_scenes.py as a dict. Stop with a message when it cannot be used.

    This page and notes_page.py are tools of the task Deliver (jev/design/KIT.md section 9)."""
    if not os.path.exists(source):
        sys.exit(f"{script}: The file {source} does not exist. Run record_scenes.py for this body first. No page is written.")
    try:
        d = dict(np.load(source))
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as err:
        sys.exit(f"{script}: Cannot read {source}: {err!r}. Remove this file, then run record_scenes.py for this body again. "
                 "No page is written.")
    # The pages draw crates and bays only. A record with no key "task" is older than the task seam and is of Deliver.
    task = str(d.get("task", "deliver"))
    if task != "deliver":
        sys.exit(f"{script}: The record {source} is of the task {task!r}, and this page reads records of the task "
                 "'deliver' only. No page is written. Give a record of a Deliver run.")
    lost =[k for k in KEYS if k not in d]
    if lost:
        sys.exit(f"{script}: The record {source} has no {', '.join(lost)}. Run record_scenes.py of this checkout again. "
                 "No page is written.")
    if d["crates"].shape[2] > len(CRATE):
        sys.exit(f"{script}: The record has {d['crates'].shape[2]} crates and the page has {len(CRATE)} colours. No page is written.")
    return d


def rule_text(d):
    """Return the action rule of the recorded evaluation in words."""
    if int(d["depth"]) < 0:
        return "the mean action of the policy" if str(d["policy"]) == "mean" else "an action sampled from the policy"
    pick = {"q": "the critic picks", "random": "a random pick"}.get(str(d["scorer"]), f"the scorer {d['scorer']}")
    return f"the search at depth {int(d['depth'])}, {pick}"


def backdrop(ax, d, i, title):
    a = float(d["arena_half"])
    ax.set_xlim(-a - 0.2, a + 0.2)
    ax.set_ylim(-a - 0.2, a + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.add_patch(Rectangle((-a, -a), 2 * a, 2 * a, fill=False, ec=EDGE, lw=1.5))
    for x0, y0, x1, y1 in d["walls"]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=STATIC, ec="none"))
    for pillar in d["pillars"][i]:
        ax.add_patch(Circle(pillar, float(d["pillar_radius"]), fc=STATIC, ec="none"))
    for k, bay in enumerate(d["bays"][i]):
        ax.add_patch(Circle(bay, float(d["bay_tol"]), fill=False, ec=CRATE[k], lw=2))
        ax.text(bay[0] + 0.42, bay[1] + 0.42, str(k + 1), color=INK2, fontsize=8, ha="center", va="center")


def robot_parts(d, i, f):
    """Return the centre, the end of the nose, and the two ends of the link (None with no crate)."""
    x, y, theta = d["robot"][i, f]
    centre, ahead = np.array([x, y]), np.array([np.cos(theta), np.sin(theta)])
    nose = centre + 1.9 * float(d["body_radius"]) * ahead
    k = int(d["held"][i, f])
    if k < 0:
        return centre, nose, None
    sign = -1.0 if str(d["body_handle"]) == "tow" else 1.0
    return centre, nose, (centre + sign * float(d["body_reach"]) * ahead, d["crates"][i, f, k])


def draw_trace(ax, d, i, title):
    """One picture of a whole scene: the paths, and the robot and the crates at the end."""
    backdrop(ax, d, i, title)
    path = d["robot"][i, :, :2]
    shade = np.linspace(0.78, 0.1, len(path) - 1)  # the path of the robot goes from light to dark
    ax.add_collection(LineCollection(np.stack([path[:-1], path[1:]], axis=1), colors=[str(s) for s in shade], lw=1.2))
    ax.plot(*path[0], marker="s", ms=6, mfc="white", mec=INK, mew=1.2, ls="none")
    for k in range(d["crates"].shape[2]):
        way = d["crates"][i, :, k]
        ax.plot(way[:, 0], way[:, 1], color=CRATE[k], lw=1.2)
        ax.add_patch(Circle(way[0], float(d["crate_radius"]), fill=False, ec=CRATE[k], lw=1, ls=(0, (2, 2))))
        ax.add_patch(Circle(way[-1], float(d["crate_radius"]), fc=CRATE[k], ec="white", lw=1, zorder=3))
        ax.text(way[-1, 0], way[-1, 1], str(k + 1), color="white", fontsize=8, ha="center", va="center", zorder=4)
    centre, nose, link = robot_parts(d, i, -1)
    if link is not None:
        ax.plot(*np.stack(link).T, color=INK2, lw=1.5, zorder=4)
    ax.plot(*np.stack([centre, nose]).T, color=INK, lw=2.5, zorder=5)
    ax.add_patch(Circle(centre, float(d["body_radius"]), fc=INK, ec="white", lw=1, zorder=5))


def static_name(d):
    """Return the name of the grey shapes in the record, or None when it has no wall and no pillar."""
    parts = (["wall"] if len(d["walls"]) else []) + (["pillar"] if d["pillars"].shape[1] else [])
    return " or ".join(parts) or None


def legend_handles(d):
    mark = dict(ls="none", marker="o", ms=11)
    static = static_name(d)
    return [
        Line2D([], [], mfc="white", mec=CRATE[0], mew=2, label="bay (its number is beside the ring)", **mark),
        Line2D([], [], mfc=CRATE[0], mec="white", label="crate at the end", **mark),
        Line2D([], [], mfc="white", mec=CRATE[0], mew=1, label="crate at the start (dashed ring)", **mark),
        Line2D([], [], color=CRATE[0], lw=1.2, label="path of a crate"),
        Line2D([], [], mfc=INK, mec="white", label="robot at the end, with its nose", **mark),
        Line2D([], [], ls="none", marker="s", ms=7, mfc="white", mec=INK, label="robot at the start"),
        Line2D([], [], color="0.45", lw=1.2, label="path of the robot (light: early, dark: late)"),
    ] + ([Line2D([], [], ls="none", marker="s", ms=11, mfc=STATIC, mec="none", label=static)] if static else [])


def save_sheet(d, scenes, names, path):
    cols = 3
    rows = -(-len(scenes) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows + 0.9), dpi=100)
    for ax in np.ravel(axes)[len(scenes):]:
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), scenes):
        draw_trace(ax, d, i, names[i])
    fig.legend(handles=legend_handles(d), loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / (4.4 * rows + 0.9)))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_animation(d, i, title, path, inches=(4.4, 4.7), fps=16, every=3):
    fig, ax = plt.subplots(figsize=inches, dpi=100)
    backdrop(ax, d, i, title)
    a, n = float(d["arena_half"]), d["crates"].shape[2]
    discs = [ax.add_patch(Circle((0, 0), float(d["crate_radius"]), fc=CRATE[k], ec="white", lw=1, zorder=3)) for k in range(n)]
    marks = [ax.text(0, 0, str(k + 1), color="white", fontsize=8, ha="center", va="center", zorder=4) for k in range(n)]
    (trail,) = ax.plot([], [], color=EDGE, lw=1, zorder=2)
    (link,) = ax.plot([], [], color=INK2, lw=1.5, zorder=4)
    (nose,) = ax.plot([], [], color=INK, lw=2.5, zorder=5)
    body = ax.add_patch(Circle((0, 0), float(d["body_radius"]), fc=INK, ec="white", lw=1, zorder=5))
    clock = ax.text(a, a + 0.3, "", color=INK2, fontsize=9, ha="right", va="bottom")
    fig.tight_layout()

    def show(f):
        for k in range(n):
            discs[k].set_center(d["crates"][i, f, k])
            marks[k].set_position(d["crates"][i, f, k])
        centre, tip, ends = robot_parts(d, i, f)
        body.set_center(centre)
        nose.set_data(*np.stack([centre, tip]).T)
        link.set_data(*(np.stack(ends).T if ends is not None else ([], [])))
        trail.set_data(*d["robot"][i, max(0, f - 60):f + 1, :2].T)
        clock.set_text(f"step {f} of {d['robot'].shape[1] - 1}")

    last = int(d["length"][i])
    frames = list(range(0, last, every)) + [last] * int(1.5 * fps)  # the last frame stays for 1.5 s
    FuncAnimation(fig, show, frames=frames).save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)


def wall_distance(d, points):
    """Return the distance from each point to the nearest wall. With no wall the distance is infinite."""
    out = np.full(points.shape[:-1], np.inf)
    for x0, y0, x1, y1 in d["walls"]:
        dx = np.maximum(np.maximum(x0 - points[..., 0], points[..., 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - points[..., 1], points[..., 1] - y1), 0.0)
        out = np.minimum(out, np.hypot(dx, dy))
    return out


def room_split_x(walls):
    """Return the x of the wall line that splits the arena into two rooms, or None for another layout.

    The layout must be walls that are each taller than wide and share one x span, as in the layout door.
    """
    if len(walls) == 0:
        return None
    x0, y0, x1, y1 = walls.T
    if not ((y1 - y0) > (x1 - x0)).all() or not ((x0 == x0[0]) & (x1 == x1[0])).all():
        return None
    return float(x0[0] + x1[0]) / 2


def facts(d):
    """Return per-scene values that the record gives with no judgement."""
    gap = np.linalg.norm(d["crates"][:, -1] - d["bays"], axis=-1)
    in_bay = gap < float(d["bay_tol"])
    free = np.arange(gap.shape[1])[None, :] != d["held"][:, -1][:, None]
    steps = np.linalg.norm(np.diff(d["robot"][:, :, :2], axis=1), axis=-1)
    split = room_split_x(d["walls"])
    side = (lambda p: np.sign(p[..., 0] - split)) if split is not None else None
    end = d["robot"][:, -1, :2]
    return {
        "in_bay": in_bay,
        "count": in_bay.sum(axis=1),
        "holds": d["held"][:, -1] >= 0,
        "beside": (~in_bay & free & (gap < BESIDE_M)).any(axis=1),
        "late_path": steps[:, -LAST:].sum(axis=1),
        "late_net": np.linalg.norm(d["robot"][:, -1, :2] - d["robot"][:, -1 - LAST, :2], axis=-1),
        "at_wall": wall_distance(d, end) < NEAR_M,
        "at_edge": float(d["arena_half"]) - np.abs(end).max(axis=-1) < NEAR_M,
        # A crate that moved away and came back has moved, so the test uses the largest distance from the start.
        "moved": np.linalg.norm(d["crates"] - d["crates"][:, :1], axis=-1).max(axis=1) > 0.05,
        "must_pass": side(d["crates"][:, 0]) != side(d["bays"]) if side else None,
        "wrong_room": side(d["crates"][:, -1]) != side(d["bays"]) if side else None,
    }


def held_for_other_room(d, f):
    """Return per scene: the robot holds a crate at the end, and the bay of that crate is in the other room."""
    rows, k = np.arange(len(f["holds"])), np.maximum(d["held"][:, -1], 0)
    return f["holds"] & f["wrong_room"][rows, k]


def caption(d, f, i):
    n = d["crates"].shape[2]
    hold = f"holds crate {int(d['held'][i, -1]) + 1}" if f["holds"][i] else "holds no crate"
    rest = [str(k + 1) for k in range(n) if not f["moved"][i, k] and not f["in_bay"][i, k]]
    still = f" Crate {', '.join(rest)} did not move." if rest else ""
    place = " It ends at a wall." if f["at_wall"][i] else ""
    return (f"Crates in the bay at the end: {int(f['count'][i])} of {n}. The robot {hold} at the end.{place} "
            f"In the last {LAST} steps it drove {f['late_path'][i]:.1f} m and ended {f['late_net'][i]:.1f} m from where "
            f"it was {LAST} steps before.{still}")


def write_page(d, f, fail, sheet, moving, solved, names, files, folder):
    n, total, bad = d["crates"].shape[2], len(fail), int(fail.sum())
    search = rule_text(d)
    grey = ((["A grey block is a wall."] if len(d["walls"]) else [])
            + (["A grey disc is a pillar."] if d["pillars"].shape[1] else [])
            + (["The gap in the wall is the door."] if f["wrong_room"] is not None else []))
    read = [f"- {' '.join(grey)}"] if grey else []
    out = [
        f"# Failed scenes: `{d['body']}`, layout options `{d['opts']}`, training seed {d['train_seed']}",
        "",
        f"Source: the best checkpoint of the run at commit `{d['commit']}`, evaluated with {search} on {total:,} scenes.",
        f"{bad:,} scenes failed ({100 * bad / total:.1f} percent). A scene fails when the {int(d['length'][fail].max())} steps end",
        "before each crate is in its bay and the robot holds no crate.",
        "`jev/workshop/record_scenes.py` ran the evaluation again and kept each step. Each scene has the outcome",
        f"of the saved evaluation ({int((d['saved_success'] != d['success']).sum())} scenes differ).",
        "`jev/workshop/failure_page.py` made this page from the record.",
        "",
        "The pictures are plots of the state of the world. They are not the camera of `jev/LABELS.md`.",
        "No person chose the scenes: the sheet shows the first failed scenes in scene order, and the animations",
        f"are the first {PER_COUNT} failed scenes for each count of crates in the bay, then the first {PER_COUNT} failed scenes",
        "in which the robot holds no crate at the end.",
        "",
        "## How to read a picture",
        "",
        "- A ring is a bay, with its number beside it. A disc with the same number and colour is its crate.",
        "- The black disc is the robot. Its short black line points ahead. A grey line from the robot to a crate is the tow link or the grip.",
        *read,
        "",
    ]
    if solved is not None:
        out += ["## A solved scene, for reference", "", f"![solved scene]({files[solved]})", ""]
    out += [
        f"## Counts over the {bad:,} failed scenes",
        "",
        "| Fact at the end of the scene | Failed scenes |",
        "|---|---|",
    ]
    for k in range(n + 1):
        note = " (the robot still holds a crate)" if k == n else ""
        out.append(f"| {k} of {n} crates in the bay{note} | {int((fail & (f['count'] == k)).sum()):,} |")
    out += [
        f"| The robot holds a crate | {int((fail & f['holds']).sum()):,} |",
        f"| The robot is less than {STAY_M} m from where it was {LAST} steps before | {int((fail & (f['late_net'] < STAY_M)).sum()):,} |",
    ]
    if len(d["walls"]):
        out.append(f"| The robot is less than {NEAR_M} m from a wall | {int((fail & f['at_wall']).sum()):,} |")
    out += [
        f"| The robot is less than {NEAR_M} m from the arena edge (from its centre) | {int((fail & f['at_edge']).sum()):,} |",
        f"| A crate that the robot does not hold is less than {BESIDE_M} m from its bay, but not in it | {int((fail & f['beside']).sum()):,} |",
    ]
    if f["wrong_room"] is not None:
        other = held_for_other_room(d, f)
        out += [
            f"| The robot holds a crate, and the bay of this crate is in the other room | {int((fail & other).sum()):,} |",
            f"| Both: it holds a crate for the other room and is less than {NEAR_M} m from a wall | {int((fail & other & f['at_wall']).sum()):,} |",
        ]
    left = fail[:, None] & ~f["in_bay"]
    out += ["", f"The failed scenes leave {int(left.sum()):,} crates out of the bay. {int((left & ~f['moved']).sum()):,} of them did not move in the scene."]
    if f["must_pass"] is not None:
        out += [
            f"{int((left & f['wrong_room']).sum()):,} of them end in the room that does not hold their bay.",
            "",
            "Success by the number of crates that start in the other room than their bay (these crates must pass the door):",
            "",
            "| Crates that must pass the door | Scenes | Success |",
            "|---|---|---|",
        ]
        need = f["must_pass"].sum(axis=1)
        out += [f"| {k} | {int((need == k).sum()):,} | {(~fail)[need == k].mean():.3f} |" for k in range(n + 1) if (need == k).any()]
    out += ["", f"## The first {len(sheet)} failed scenes", "", "Each panel shows one whole scene.", "", "![traces](traces.png)", "",
            "## Failed scenes in motion", ""]
    for i in moving:
        out += [f"**{names[i]}.** {caption(d, f, i)}", "", f"![{names[i]}]({files[i]})", ""]
    open(os.path.join(folder, "README.md"), "w").write("\n".join(out))


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: failure_page.py <scenes file of record_scenes.py> <page folder>")
    source, folder = sys.argv[1], sys.argv[2]
    d = load_record(source, "failure_page.py")
    fail = ~d["success"]
    if not fail.any():
        sys.exit("The record has no failed scene. No page is written.")
    f = facts(d)
    order = np.flatnonzero(fail)
    names = {int(i): f"seed {int(d['seed'][i])}, scene {int(d['row'][i])}" for i in range(len(fail))}
    sheet = [int(i) for i in order[:SHEET]]
    moving = [int(i) for k in range(d["crates"].shape[2] + 1) for i in order[f["count"][order] == k][:PER_COUNT]]
    moving += [int(i) for i in order[~f["holds"][order]][:PER_COUNT] if int(i) not in moving]
    solved = int(np.flatnonzero(d["success"])[0]) if d["success"].any() else None
    files = {i: f"scene_{int(d['seed'][i])}_{int(d['row'][i])}.gif" for i in moving + ([solved] if solved is not None else [])}
    # An old picture that the new page does not name would stay in the folder and look current.
    stale = sorted(set(os.listdir(folder)) - {"README.md", "traces.png", *files.values()}) if os.path.isdir(folder) else []
    if stale:
        sys.exit(f"The folder {folder} holds {', '.join(stale)}, and the new page does not write these files. "
                 "Remove them or give an empty folder. No page is written.")
    os.makedirs(folder, exist_ok=True)
    save_sheet(d, sheet, {i: f"{names[i]}: {int(f['count'][i])} in the bay" for i in sheet}, os.path.join(folder, "traces.png"))
    for i, name in files.items():
        save_animation(d, i, names[i], os.path.join(folder, name))
    write_page(d, f, fail, sheet, moving, solved, names, files, folder)
    print(f"wrote {folder}/README.md, traces.png, and {len(files)} animations")


if __name__ == "__main__":
    main()
