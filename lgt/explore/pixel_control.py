"""What do the pictures hand over before any training? A control outside PLAN.md (2026-12-08).

    python explore/pixel_control.py > explore/out/pixel_control.txt

Paired scenes as scripts/pairs.py (6,000 scenes, seed 7, free robot pose). Three spaces, each
reduced to 32 dimensions by a PCA on the fit scenes: raw pixels (16 x 16 cells), the encoder of
scratch.py at its first weights, and the frozen backbones of the gate. For each space and each
camera of the gripper: the control of scripts/align.py (a rotation between the two spaces, then an
MLP read of the box position), and the same read through a ridge map. It reads runs/step0 only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import align as A  # noqa: E402
import pairs as P  # noqa: E402
import scratch as S  # noqa: E402

from lgt import align as M  # noqa: E402
from lgt import backbone as B  # noqa: E402
from lgt.probe import fit_mlp  # noqa: E402
from lgt.record import ROOT  # noqa: E402
from lgt.render import BACKGROUND, render  # noqa: E402
from lgt.sim import SimConfig  # noqa: E402
from lgt.task import CHUNK, draw_box, free_robot  # noqa: E402

SCENES, SEED, PROBE_STEPS = 6000, 7, 3000


def main() -> None:
    dev, cfg = torch.device("cuda" if torch.cuda.is_available() else "cpu"), SimConfig()
    parts = P.split(SCENES)
    gen = torch.Generator().manual_seed(SEED)
    box = draw_box(SCENES, cfg, gen)
    robot = {"pusher": free_robot(box, cfg, gen), "gripper": free_robot(box, cfg, gen)}
    xy = box[:, :2].to(dev)

    def same(x: Tensor) -> Tensor:
        return x

    @torch.no_grad()
    def space(fn, form: str, grid: Tensor | None = None) -> Tensor:
        out = []
        for i in range(0, SCENES, CHUNK):
            img = render(box[i:i + CHUNK].to(dev), robot[form][i:i + CHUNK].to(dev), form, cfg)
            if grid is not None:
                img = nn.functional.grid_sample(img - BACKGROUND, grid.expand(img.shape[0], -1, -1, -1),
                                                align_corners=False) + BACKGROUND
            out.append(fn(img).flatten(1).float())
        return P.pca(torch.cat(out), parts["fit"]).to(dev)

    def report(name: str, a: Tensor, b: Tensor) -> None:
        fit, sel, rep = parts["fit"], parts["select"], parts["report"]
        for d, (src, dst) in {"pusher_to_gripper": (a, b), "gripper_to_pusher": (b, a)}.items():
            c = A.control(src, dst, xy, parts, None, same, PROBE_STEPS)
            ridge, _ = M.select_ridge(A.rows(src, fit), A.rows(dst, fit), A.rows(src, sel), A.rows(dst, sel), same)
            probe = fit_mlp(A.rows(dst, fit), A.rows(xy, fit), PROBE_STEPS)
            r = A.error_m(probe(M.apply(ridge, same, z=A.rows(src, rep))), A.rows(xy, rep))
            print(f"{name:34s} {d:18s} rotation {c['rotation']['median_m']:.3f} m, ridge {r['median_m']:.3f} m, "
                  f"native {c['native']['median_m']:.3f} m", flush=True)

    def pixels(img: Tensor) -> Tensor:
        return nn.functional.adaptive_avg_pool2d(img, 16)

    frozen = {f: B.load(ROOT / "runs", B.PRIMARY[f], S.G, dev) for f in ("pusher", "gripper")}
    for view, camera in S.VIEWS.items():
        grid = None if camera is None else S.camera_grid(**camera, device=dev)
        print(f"gripper camera: {view} {camera or '(the shared camera of the gate)'}")
        report("raw pixels, 16 x 16", space(pixels, "pusher"), space(pixels, "gripper", grid))
        for seed in (0, 1, 2):          # the encoder object applies its own camera
            report(f"encoder at first weights, seed {seed}", space(S.ScratchBackbone("pusher", seed, S.G, dev).features, "pusher"),
                   space(S.ScratchBackbone("gripper", seed, S.G, dev, view).features, "gripper"))
        report("frozen backbones of the gate", space(frozen["pusher"].features, "pusher"),
               space(frozen["gripper"].features, "gripper", grid))


if __name__ == "__main__":
    main()
