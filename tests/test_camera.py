"""Acceptance criteria of jev/design/CAMERA.md section 10, and the draw list of Deliver (7.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from qwm.camera import COLOURS, Camera, SceneSpec, Shapes, clip_index, gather_frames, render, render_clip
from qwm.workshop import WorkshopConfig, WorkshopEnv

CRATE_COLOURS = ("crate_0", "crate_1", "crate_2")
DELIVER_KEYS = ("robot", "crates", "bays", "pillars", "held")


def _colours(names, device) -> torch.Tensor:
    return torch.tensor([COLOURS[k] for k in names], dtype=torch.uint8, device=device).reshape(-1, 3)


def _const(values, num_scenes: int, device) -> torch.Tensor:
    """Return float32 [E, n, k] from a list of n rows of k values, the same in each scene."""
    t = torch.tensor(values, dtype=torch.float32, device=device)
    return t[None].expand(num_scenes, *t.shape).contiguous()


def deliver_draw(state: dict[str, torch.Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
    """Return the draw list of Deliver (CAMERA.md section 7.2). It moves to the Deliver task file later."""
    missing = [k for k in DELIVER_KEYS if k not in state]
    if missing:
        raise ValueError(f"deliver_draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Deliver task.")
    robot, crates, bays, pillars, held = (state[k] for k in DELIVER_KEYS)
    e, n, dev = crates.shape[0], crates.shape[1], crates.device
    if n > len(CRATE_COLOURS):
        raise ValueError(f"deliver_draw: the state has {n} crates and the colour table has {len(CRATE_COLOURS)} crate colours. Nothing was drawn. Add a checked crate colour to COLOURS.")
    a = spec.arena_half
    xy, u = robot[:, :2], torch.stack((torch.cos(robot[:, 2]), torch.sin(robot[:, 2])), dim=-1)
    col = lambda like, value: torch.full((*like.shape[:-1], 1), value, device=dev)  # noqa: E731
    rows = torch.arange(e, device=dev)
    if spec.body_handle == "grip":
        arm = torch.cat((xy, xy + spec.body_reach * u), dim=-1)
        arm_show = None
    else:
        arm = torch.cat((xy - spec.body_reach * u, crates[rows, held.clamp(min=0)]), dim=-1)
        arm_show = (held >= 0)[:, None]
    crate_on = state.get("crate_on")
    return (
        Shapes("floor", "box", _const([[-a, -a, a, a]], e, dev), _colours(["floor"], dev)),
        Shapes("walls", "box", _const(spec.walls, e, dev).reshape(e, -1, 4), _colours(["static"] * len(spec.walls), dev)),
        Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), _colours(["static"] * pillars.shape[1], dev)),
        Shapes("bays", "ring", torch.cat((bays, col(bays, spec.bay_tol), col(bays, 0.06)), dim=-1), _colours(CRATE_COLOURS[:n], dev)),
        Shapes("arm", "segment", torch.cat((arm, col(xy, 0.04)), dim=-1)[:, None], _colours(["arm"], dev), arm_show),
        Shapes(
            "held_rim", "ring", torch.cat((crates, col(crates, spec.crate_radius), col(crates, 0.3)), dim=-1),
            _colours(["held_rim"] * n, dev), held[:, None] == torch.arange(n, device=dev)[None, :],
        ),
        Shapes("crates", "disc", torch.cat((crates, col(crates, spec.crate_radius)), dim=-1), _colours(CRATE_COLOURS[:n], dev), crate_on),
        Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], _colours(["robot"], dev)),
        Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], _colours(["robot"], dev)),
    )


# ---- fixtures ---------------------------------------------------------------------------------


def _spec(handle: str = "grip", walls=()) -> SceneSpec:
    return SceneSpec(4.5, 0.3, 0.35, 0.3, 0.2, 0.5, handle, tuple(walls), ())


def _random_state(num_scenes: int, seed: int, num_crates: int = 3) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    box = lambda *s: torch.rand(*s, generator=g) * 7.0 - 3.5  # noqa: E731
    robot = torch.cat((box(num_scenes, 2), torch.rand(num_scenes, 1, generator=g) * 6.3), dim=-1)
    held = torch.randint(-1, num_crates, (num_scenes,), generator=g)
    return {"robot": robot, "crates": box(num_scenes, num_crates, 2), "bays": box(num_scenes, num_crates, 2), "pillars": box(num_scenes, 2, 2), "held": held}


def _slice(draw, i: int):
    """Return the draw list of scene i alone, from the draw list of a batch."""
    one = lambda t: None if t is None else t[i : i + 1]  # noqa: E731
    return tuple(Shapes(s.name, s.kind, one(s.geom), s.colour if s.colour.dim() == 2 else one(s.colour), one(s.show)) for s in draw)


def _floor_and(shapes, num_scenes: int = 1, a: float = 4.5):
    return (Shapes("floor", "box", _const([[-a, -a, a, a]], num_scenes, "cpu"), _colours(["floor"], "cpu")), *shapes)


def _px(colour: str) -> list[int]:
    return list(COLOURS[colour])


# ---- criteria ---------------------------------------------------------------------------------


def test_1_known_scene():
    n, cam = 64, Camera(64, 4.75)
    centre = (32 + 0.5) / n * 9.5 - 4.75  # the pixel centre of column 32, and of row 32 at y = -centre
    crate = Shapes("crates", "disc", _const([[centre, -centre, 0.3]], 1, "cpu"), _colours(["crate_0"], "cpu"))
    img = render(_floor_and([crate]), cam)[0]
    assert img[32, 32].tolist() == _px("crate_0")
    assert img[32, 37].tolist() == _px("floor")  # 5 px from the centre: 2.98 px outside the edge
    assert img[0, 0].tolist() == _px("outside")
    far = Shapes("crates", "disc", _const([[2.0, 2.0, 0.3]], 1, "cpu"), _colours(["crate_0"], "cpu"))
    rows, cols = (render(_floor_and([far]), cam)[0] == torch.tensor(_px("crate_0"), dtype=torch.uint8)).all(-1).nonzero(as_tuple=True)
    assert len(rows) > 0 and bool((rows < n // 2).all()) and bool((cols > n // 2).all())
    # A point off the line y = x: a picture with x and y swapped, or mirrored, must fail here.
    # With 8 pixels and half_view 4 a pixel is 1 m: x = 2.5 is column 6, y = -1.5 is row 5.
    probe = Shapes("crates", "disc", _const([[2.5, -1.5, 0.3]], 1, "cpu"), _colours(["crate_0"], "cpu"))
    small = render((probe,), Camera(8, 4.0, min_feature_px=0.5))[0]
    hit = (small.float() - torch.tensor(_px("outside")).float()).abs().sum(-1).nonzero()
    assert hit.tolist() == [[5, 6]]


def test_2_repeat_gives_equal_bits():
    draw, cam = deliver_draw(_random_state(16, 1), _spec()), Camera(96, 4.75)
    assert torch.equal(render(draw, cam), render(draw, cam))


@pytest.mark.parametrize("handle", ["grip", "tow"])
def test_3_batch_and_chunks(handle):
    n = 80
    draw = deliver_draw(_random_state(8, 2), _spec(handle, walls=[(-0.3, 1.2, 0.3, 4.5)]))
    whole = render(draw, Camera(n, 4.75))
    for i in range(8):
        assert torch.equal(whole[i : i + 1], render(_slice(draw, i), Camera(n, 4.75)))
    assert torch.equal(whole, render(draw, Camera(n, 4.75, max_pixels_per_call=n * n)))
    assert torch.equal(whole, render(draw, Camera(n, 4.75, max_pixels_per_call=3 * n * n)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="criterion 4 needs CUDA")
def test_4_cpu_and_gpu_agree():
    state = _random_state(32, 3)
    cam = Camera(128, 4.75)
    cpu = render(deliver_draw(state, _spec("tow")), cam)
    gpu = render(deliver_draw({k: v.cuda() for k, v in state.items()}, _spec("tow")), cam).cpu()
    assert int((cpu.int() - gpu.int()).abs().max()) <= 1


def test_5_held_crate_on_its_bay():
    spec, n, h = _spec("grip"), 128, 4.75
    state = {
        "robot": torch.tensor([[-2.0, -2.0, 0.0]]),
        "crates": torch.tensor([[[1.0, 1.0], [3.0, -3.0], [-3.0, 3.0]]]),
        "bays": torch.tensor([[[1.0, 1.0], [2.0, -3.0], [-3.0, 2.0]]]),
        "pillars": torch.zeros(1, 0, 2),
        "held": torch.tensor([0]),
    }
    img = render(deliver_draw(state, spec), Camera(n, h))[0]
    to_px = lambda v: int((v + h) / (2 * h) * n)  # noqa: E731
    assert img[to_px(-1.0), to_px(1.0)].tolist() == _px("crate_0")
    assert img[to_px(-1.0), to_px(1.0 + 0.38)].tolist() == _px("held_rim")  # the rim covers the bay ring


def _picture(*shapes) -> torch.Tensor:
    return render(_floor_and(shapes), Camera(64, 4.75))[0]


def test_6_each_kit_part_changes_the_picture():
    gate = [[-0.3, -1.2, 0.3, 1.2]]
    closed = _picture(Shapes("gate", "box", _const(gate, 1, "cpu"), _colours(["gate"], "cpu")))
    opened = _picture(Shapes("gate", "box_ring", _const([gate[0] + [0.06]], 1, "cpu"), _colours(["gate"], "cpu")))
    assert closed[32, 32].tolist() == _px("gate") and opened[32, 32].tolist() == _px("floor")

    pad_off = _picture(Shapes("pad", "ring", _const([[1.0, 1.0, 0.4, 0.06]], 1, "cpu"), _colours(["pad"], "cpu")))
    pad_on = _picture(Shapes("pad", "disc", _const([[1.0, 1.0, 0.4]], 1, "cpu"), _colours(["pad"], "cpu")))
    assert not torch.equal(pad_off, pad_on)

    stages = [_picture(Shapes("pot", "ring", _const([[0.0, 0.0, 0.5, 0.12]], 1, "cpu"), _colours([f"stage_{k}"], "cpu"))) for k in range(4)]
    assert len({tuple(s.flatten().tolist()) for s in stages}) == 4

    def timer(share: float) -> torch.Tensor:
        back = Shapes("timer_back", "box", _const([[-2.0, 3.0, 2.0, 3.2]], 1, "cpu"), _colours(["timer_back"], "cpu"))
        bar = Shapes("timer", "box", _const([[-2.0, 3.0, -2.0 + 4.0 * share, 3.2]], 1, "cpu"), _colours(["timer"], "cpu"))
        return _picture(back, bar)

    assert not torch.equal(timer(0.3), timer(0.6))

    def mover(x: float) -> torch.Tensor:
        track = Shapes("track", "segment", _const([[-3.0, -2.0, 3.0, -2.0, 0.05]], 1, "cpu"), _colours(["mover_track"], "cpu"))
        disc = Shapes("mover", "disc", _const([[x, -2.0, 0.35]], 1, "cpu"), _colours(["mover"], "cpu"))
        return _picture(track, disc)

    assert not torch.equal(mover(-1.0), mover(1.0))

    spec = _spec()
    state = _random_state(1, 6) | {"held": torch.tensor([-1])}
    every = deliver_draw(state, spec)
    hidden = deliver_draw(state | {"crate_on": torch.tensor([[True, False, True]])}, spec)
    i = [s.name for s in every].index("crates")
    crates = every[i]
    without = (*every[:i], Shapes("crates", "disc", crates.geom[:, [0, 2]], crates.colour[[0, 2]]), *every[i + 1 :])
    cam = Camera(64, 4.75)
    assert torch.equal(render(hidden, cam), render(without, cam))
    assert not torch.equal(render(hidden, cam), render(every, cam))


def test_7_quarter_pixel_move_changes_a_pixel():
    cam = Camera(64, 4.75)
    px = 9.5 / 64
    for x in (0.0, 0.37, 1.11):
        a = render(_floor_and([Shapes("c", "disc", _const([[x, 0.2, 0.3]], 1, "cpu"), _colours(["crate_0"], "cpu"))]), cam)
        b = render(_floor_and([Shapes("c", "disc", _const([[x + 0.25 * px, 0.2, 0.3]], 1, "cpu"), _colours(["crate_0"], "cpu"))]), cam)
        assert not torch.equal(a, b)


def test_8_record_path_equals_live_path():
    cfg = WorkshopConfig(arena_half=5.0, layout="door", num_pillars=2)
    env = WorkshopEnv(8, body="car", device="cpu", cfg=cfg, seed=0)
    env.reset()
    g = torch.Generator().manual_seed(8)
    live = [env.state()]
    for _ in range(5):
        env.step(torch.rand(8, 1, 3, generator=g) * 2.0 - 1.0)
        live.append(env.state())
    record = {
        "robot": np.stack([s["robot"].numpy() for s in live], axis=1).astype(np.float64),
        "crates": np.stack([s["crates"].numpy() for s in live], axis=1).astype(np.float64),
        "held": np.stack([s["held"].numpy() for s in live], axis=1).astype(np.int8),
        "bays": live[0]["bays"].numpy(), "pillars": live[0]["pillars"].numpy(),
        "length": np.full(8, 5, dtype=np.int64), "walls": env.walls.numpy(),
        "arena_half": np.float64(5.0), "crate_radius": np.float64(cfg.crate_radius), "bay_tol": np.float64(cfg.bay_tol),
        "pillar_radius": np.float64(cfg.pillar_radius), "body_radius": np.float64(env.body.radius),
        "body_reach": np.float64(env.body.reach), "body_handle": np.array(env.body.handle),
    }
    spec = SceneSpec.from_record(record)
    assert spec == SceneSpec.from_env(env)
    cam = Camera(64, spec.arena_half + 0.25)
    rows = torch.tensor([7, 2, 5, 0, 1, 3, 6, 4])
    index = clip_index(torch.from_numpy(record["length"])[rows], 6, 1, "end")
    frames = gather_frames(record, ("robot", "crates", "held"), ("bays", "pillars"), rows, index, "cpu")
    clip = render_clip(deliver_draw, frames, spec, cam)
    assert clip.shape == (8, 6, 64, 64, 3)
    for t, state in enumerate(live):
        assert torch.equal(clip[:, t], render(deliver_draw({k: state[k][rows] for k in DELIVER_KEYS}, spec), cam))


def test_9_clip_index():
    assert clip_index(torch.tensor([5]), 3, 2, "end").tolist() == [[1, 3, 5]]
    assert clip_index(torch.tensor([1]), 3, 2, "end").tolist() == [[0, 0, 1]]
    assert clip_index(torch.tensor([10]), 3, 1, "spread").tolist() == [[0, 5, 10]]
    assert clip_index(torch.tensor([7]), 1, 1, "spread").tolist() == [[7]]


def _raises(match: str, fn, *args, **kwargs):
    with pytest.raises(ValueError, match=match):
        fn(*args, **kwargs)


def test_10_failure_modes():
    cam, spec = Camera(32, 4.75), _spec()
    ok = lambda name="crates": Shapes(name, "disc", _const([[0.0, 0.0, 0.3]], 2, "cpu"), _colours(["crate_0"], "cpu"))  # noqa: E731

    _raises(r"no keys \['bays', 'pillars'\]", deliver_draw, {"robot": 0, "crates": 0, "held": 0}, spec)
    _raises("4 crates", deliver_draw, _random_state(1, 0, num_crates=4), spec)

    _raises("'crates'.*kind 'star'", render, (Shapes("crates", "star", ok().geom, ok().colour),), cam)
    _raises("'crates'.*geom of shape", render, (Shapes("crates", "ring", ok().geom, ok().colour),), cam)
    _raises("'crates'.*dtypes", render, (Shapes("crates", "disc", ok().geom.double(), ok().colour),), cam)
    _raises("'pads'.*E = 3", render, (ok(), Shapes("pads", "disc", _const([[0.0, 0.0, 0.3]], 3, "cpu"), ok().colour)), cam)
    _raises("'pads'.*colour of shape", render, (ok(), Shapes("pads", "disc", ok().geom, _colours(["pad", "pad"], "cpu"))), cam)
    _raises("'pads'.*show of shape", render, (ok(), Shapes("pads", "disc", ok().geom, ok().colour, torch.ones(2, 2, dtype=torch.bool))), cam)
    _raises("'pads'.*devices.*meta", render, (ok(), Shapes("pads", "disc", ok().geom.to("meta"), ok().colour)), cam)

    bad = ok("pads").geom.clone()
    bad[0, 0, 0], bad[1, 0, 2] = math.nan, math.inf
    _raises("'pads' has 2 geom values that are not finite", render, (ok(), Shapes("pads", "disc", bad, ok().colour)), cam)
    _raises("'tiny'.*radius 0.05 m.*0.2969 m", render, (Shapes("tiny", "disc", _const([[0.0, 0.0, 0.05]], 2, "cpu"), ok().colour),), cam)
    hidden = Shapes("tiny", "disc", _const([[0.0, 0.0, 0.05]], 2, "cpu"), ok().colour, torch.zeros(2, 1, dtype=torch.bool))
    assert render((hidden,), cam).shape == (2, 32, 32, 3)  # a hidden disc is not drawn, so it is not checked

    for pixels, half in ((0, 4.75), (32, 0.0), (32, math.inf), (32, math.nan)):
        _raises("Camera", Camera, pixels, half)
    _raises("empty", render, (), cam)

    for args in ((torch.tensor([5]), 0, 1, "end"), (torch.tensor([5]), 3, 0, "end"), (torch.tensor([-1]), 3, 1, "end"), (torch.tensor([5]), 3, 1, "middle")):
        _raises("clip_index", clip_index, *args)
    _raises(r"no keys \['crates'\]", gather_frames, {"robot": np.zeros((1, 2, 3))}, ["robot", "crates"], [], torch.tensor([0]), torch.tensor([[0, 1]]), "cpu")
    _raises(r"no keys \['walls'\]", SceneSpec.from_record, {k: 1.0 for k in ("arena_half", "crate_radius", "bay_tol", "pillar_radius", "body_radius", "body_reach")} | {"body_handle": "tow"})

    outside = Shapes("far", "disc", _const([[20.0, 0.0, 0.3]], 2, "cpu"), ok().colour)
    assert torch.equal(render(_floor_and([outside], 2), cam), render(_floor_and([], 2), cam))  # cut by the edge, no error


def test_review_reversed_box_raises():
    box = Shapes("walls", "box", _const([[1.0, -1.0, -1.0, 1.0]], 1, "cpu"), _colours(["static"], "cpu"))
    with pytest.raises(ValueError, match="walls"):
        render((box,), Camera(32, 4.75))


def test_review_overflow_raises():
    line = Shapes("link", "segment", _const([[-3e38, 0.0, 3e38, 0.0, 0.1]], 1, "cpu"), _colours(["arm"], "cpu"))
    with pytest.raises(ValueError, match="not finite"):
        render((line,), Camera(32, 4.75))


def test_review_gather_frames_checks_rows_and_index():
    # Scene s holds the value 10 * s + frame, so a frame of the wrong scene shows.
    record = {"robot": np.arange(3)[:, None, None] * 10.0 + np.arange(6)[None, :, None] + np.zeros((3, 6, 3))}
    length = torch.tensor([5, 2, 4])
    rows = torch.tensor([2, 0])
    index = clip_index(length[rows], 2, 1, "end")
    out = gather_frames(record, ["robot"], [], rows, index, "cpu")["robot"]
    assert out[..., 0].tolist() == [[23.0, 24.0], [4.0, 5.0]]
    with pytest.raises(ValueError, match="same E"):
        gather_frames(record, ["robot"], [], rows, clip_index(length, 2, 1, "end"), "cpu")
    with pytest.raises(ValueError, match="outside"):
        gather_frames(record, ["robot"], [], rows, index + 5, "cpu")
