import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "gifs"
FPS = 20
HOLD = 30

BLUE, AQUA, YELLOW, RED = "#2a78d6", "#1baf7a", "#eda100", "#d64541"
INK, MUTED, GRID, BOX, GOAL = "#1f1f1e", "#6b6a64", "#e4e3de", "#8a6d4b", "#1baf7a"
TYPE_COLOR = {0: BLUE, 1: RED, 2: YELLOW}
TYPE_NAME = {0: "Pusher", 1: "Gripper", 2: "Scout"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 11,
})


def corners(pose, half):
    x, y, th = pose
    hx, hy = half
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    c, s = np.cos(th), np.sin(th)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


class Panel:
    def __init__(self, ax, meta, ep, title):
        self.ep, self.meta = ep, meta
        a = meta["arena_half"]
        ax.set_xlim(-a, a)
        ax.set_ylim(-a, a)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(MUTED)
        ax.set_facecolor("#fbfaf7")
        ax.set_title(title, fontsize=13, color=INK, pad=6)
        half = meta["payload_half"]
        ax.add_patch(Polygon(corners(ep["goal"], half), closed=True, fill=True, fc=GOAL, alpha=0.18,
                             ec=GOAL, lw=1.8, ls="--", zorder=1))
        ax.text(ep["goal"][0], ep["goal"][1], "goal", ha="center", va="center", fontsize=9, color=GOAL, zorder=1)
        self.trail, = ax.plot([], [], color=BOX, lw=1.0, alpha=0.45, zorder=2)
        self.box = Polygon(corners(ep["payload"][0], half), closed=True, fc=BOX, ec="#5c4630", lw=1.2, zorder=3)
        ax.add_patch(self.box)
        r = meta["robot_radius"]
        self.robots = []
        for k, t in enumerate(ep["types"]):
            c = Circle(ep["robots"][0][k], r, fc=TYPE_COLOR[t], ec="white", lw=1.0, zorder=4)
            ax.add_patch(c)
            self.robots.append(c)
        self.clock = ax.text(0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=10, color=MUTED)
        self.banner = ax.text(0.5, 0.06, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=13,
                              fontweight="bold", zorder=6)

    def draw(self, i):
        ep, meta = self.ep, self.meta
        n = len(ep["payload"])
        j = min(i, n - 1)
        self.box.set_xy(corners(ep["payload"][j], meta["payload_half"]))
        path = np.array(ep["payload"][: j + 1])
        self.trail.set_data(path[:, 0], path[:, 1])
        for k, c in enumerate(self.robots):
            c.center = ep["robots"][j][k]
            latched = ep["latched"][j][k] if j < len(ep["latched"]) else 0
            c.set_edgecolor(INK if latched else "white")
            c.set_linewidth(2.2 if latched else 1.0)
        self.clock.set_text(f"t = {j * meta['dt']:.1f} s")
        if j == n - 1:
            if ep["success"]:
                self.banner.set_text(f"Success in {j * meta['dt']:.1f} s")
                self.banner.set_color(GOAL)
            else:
                self.banner.set_text("Failed: time limit reached")
                self.banner.set_color(RED)
        return [self.box, self.trail, self.clock, self.banner, *self.robots]


def legend(fig, y):
    handles = [Line2D([], [], marker="o", ls="", ms=9, mfc=TYPE_COLOR[t], mec="white", label=TYPE_NAME[t])
               for t in (0, 1, 2)]
    handles.append(Line2D([], [], marker="o", ls="", ms=9, mfc=RED, mec=INK, mew=2, label="Gripper attached"))
    handles.append(Line2D([], [], marker="s", ls="", ms=10, mfc=BOX, mec="#5c4630", label="Box"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=5, frameon=False, fontsize=10,
               handletextpad=0.3, columnspacing=1.1)


def render(fig, panels, frames, path):
    anim = FuncAnimation(fig, lambda i: [a for p in panels for a in p.draw(i)], frames=frames + HOLD,
                         interval=1000 / FPS, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=100)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="run0/final_mjlab_s0")
    p.add_argument("--baseline", type=int, default=0)
    p.add_argument("--search", type=int, default=4)
    p.add_argument("--single", type=int, default=5)
    args = p.parse_args()
    data = json.loads((ROOT / "results" / args.run / "results" / "episodes.json").read_text())
    eps = data["episodes"]
    OUT.mkdir(parents=True, exist_ok=True)

    base, search = eps[args.baseline], eps[args.search]
    assert base["goal"] == search["goal"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.9))
    fig.suptitle("Same starting layout, message age $L=1$", fontsize=14, color=INK, y=0.985)
    panels = [Panel(axes[0], data, base, "Mean action (no search)"),
              Panel(axes[1], data, search, "World model search, depth 2")]
    legend(fig, 0.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.1, wspace=0.06)
    render(fig, panels, max(len(base["payload"]), len(search["payload"])), OUT / "comparison.gif")

    one = eps[args.single]
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    panels = [Panel(ax, data, one, "Six robots transporting the box with search")]
    legend(fig, 0.0)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.12)
    render(fig, panels, len(one["payload"]), OUT / "search_episode.gif")


if __name__ == "__main__":
    main()
