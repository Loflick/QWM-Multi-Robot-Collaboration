"""Rules of PLAN.md section 10 on synthetic per-episode data with known answers, and the report
script on a root that holds almost nothing."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

from lgt import verdict as V
from lgt.record import ROOT

N, R = 400, 2000          # episodes of one swap; bootstrap resamples (enough for stable tests)


def eps(rate: float, n: int = N, offset: int = 0) -> torch.Tensor:
    """Per-episode success with an exact mean: round(rate * n) successes, rolled by `offset`."""
    x = torch.zeros(n)
    x[: round(rate * n)] = 1.0
    return x.roll(offset)


def pair(rk: float, ctrl: float = 0.1, mean: float = 0.1, native: float = 0.9) -> dict[str, torch.Tensor]:
    # Controls draw different episodes, so they are not one copy of the same series.
    return {"rotation_k": eps(rk), "random": eps(ctrl, offset=7), "shuffled": eps(ctrl, offset=91),
            "mean": eps(mean, offset=173), "native": eps(native)}


def h1_of_pairs(pairs: list[dict], pos: list[float]) -> str:
    d = [V.interval(torch.stack([p[k] for k in ("rotation_k", "random", "shuffled", "mean")]), V.d_stat, R) for p in pairs]
    ret = [V.interval(torch.stack([p[k] for k in ("rotation_k", "mean", "native")]), V.retention_stat, R) for p in pairs]
    return V.h1([x[1] for x in d], [x[0] for x in ret], pos)


def test_retention_point_interval_and_undefined():
    vals = torch.stack((eps(0.6), eps(0.2, offset=33), eps(0.9)))
    point, lo, hi = V.interval(vals, V.retention_stat, R)
    assert point == pytest.approx((0.6 - 0.2) / (0.9 - 0.2))
    assert lo < point < hi and hi - lo < 0.3
    same = torch.stack((eps(0.3), eps(0.5), eps(0.5)))          # native equals mean: retention is undefined
    assert math.isnan(V.interval(same, V.retention_stat, R)[0])


def test_d_recomputes_the_best_control_in_every_resample():
    # Two controls with the same mean on disjoint halves, so their resampled means sum to 1 and the
    # best of both never falls below 0.5. A fixed best control (random) falls below 0.5 in half the
    # resamples. The map succeeds in 11 of every 20 episodes, apart from the two halves.
    rk = (torch.arange(N) % 20 < 11).float()
    random, shuffled = eps(0.5), eps(0.5, offset=N // 2)
    vals = torch.stack((rk, random, shuffled, eps(0.0)))
    point, lo, hi = V.interval(vals, V.d_stat, R)
    fixed = V.interval(vals[:2], lambda m: m[:, 0] - m[:, 1], R)
    assert point == pytest.approx(0.05) and fixed[0] == pytest.approx(0.05)
    assert hi < fixed[2] - 0.01                          # the max over controls pulls the interval down
    # The same draws by hand: one index set for all four series, the max taken inside each draw.
    gen, draws = torch.Generator().manual_seed(V.BOOT_SEED), []
    for start in range(0, R, 500):
        idx = torch.randint(0, N, (min(500, R - start), N), generator=gen)
        m = vals[:, idx].mean(-1)
        draws.append(m[0] - torch.maximum(torch.maximum(m[1], m[2]), m[3]))
    draws = torch.cat(draws)
    assert lo == pytest.approx(float(draws.quantile(0.025))) and hi == pytest.approx(float(draws.quantile(0.975)))


@pytest.mark.parametrize("rk, pos, expected", [
    (0.8, 1.5, V.STRONG),          # retention 0.875
    (0.6, 1.5, V.PASS),            # retention 0.625
    (0.8, 2.5, V.WEAK),            # retention high, but the position read is too far from native
    (0.4, 1.5, V.WEAK),            # retention 0.375
    (0.15, 1.5, V.FAIL),           # retention 0.0625, below 0.25
])
def test_h1_verdicts(rk, pos, expected):
    assert h1_of_pairs([pair(rk) for _ in range(6)], [pos] * 6) == expected


def test_h1_fail_when_d_is_above_zero_in_fewer_than_4_pairs():
    pairs = [pair(0.8)] * 3 + [pair(0.1)] * 3       # d is zero in three pairs
    assert h1_of_pairs(pairs, [1.0] * 6) == V.FAIL


def test_h1_no_verdict_on_missing_or_undefined_input():
    assert V.h1([0.1] * 5 + [None], [0.8] * 6, [1.0] * 6) == V.NO_VERDICT
    assert V.h1([0.1] * 6, [0.8] * 5 + [float("nan")], [1.0] * 6) == V.NO_VERDICT
    assert V.h1([0.1] * 5, [0.8] * 5, [1.0] * 5) == V.NO_VERDICT


def h2_of(on: list[float], off: list[float], match: bool | None = True, pre: bool = True,
          mean_mode_sign: float = 1.0) -> str:
    """r from per-episode data of 6 pairs. `on` and `off` are the rotation_k rates of each pair."""
    groups, r_search = [], []
    for a, b in zip(on, off):
        g = torch.stack([eps(a), eps(0.1, offset=5), eps(0.9), eps(b, offset=200), eps(0.1, offset=9), eps(0.9)])
        groups.append(g)
        r_search.append(V.interval(g, V.r_stat, R)[0])
    _, lo, hi = V.stratified_interval(groups, V.r_stat, R)
    r_mean = [mean_mode_sign * x for x in r_search]
    return V.h2(pre, match, r_search, r_mean, r_search, lo, hi)


def test_h2_verdicts():
    assert h2_of([0.8] * 6, [0.4] * 6) == V.SUPPORTED
    assert h2_of([0.4] * 6, [0.8] * 6) == V.REVERSED
    assert h2_of([0.8] * 6, [0.4] * 6, mean_mode_sign=-1.0) == V.NOT_SUPPORTED     # the mean action disagrees
    assert h2_of([0.8] * 5 + [0.3], [0.4] * 6) == V.NOT_SUPPORTED                    # one pair below zero
    assert h2_of([0.8] * 6, [0.4] * 6, match=False) == V.CONFOUNDED
    assert h2_of([0.8] * 6, [0.4] * 6, match=None) == V.NO_VERDICT
    assert h2_of([0.8] * 6, [0.4] * 6, pre=False) == V.NO_VERDICT


def test_h2_interval_can_block_support():
    # r is barely above zero in every pair: all signs hold, but the interval of the mean includes zero.
    assert h2_of([0.41] * 6, [0.40] * 6) == V.NOT_SUPPORTED


def test_stratified_interval_resamples_each_group_alone():
    a, b = torch.stack([eps(0.2)]), torch.stack([eps(0.8, n=100)])
    point, lo, hi = V.stratified_interval([a, b], V.first, R)
    assert point == pytest.approx(0.5) and lo < 0.5 < hi


def test_match_rule():
    assert V.match_rule([0.80] * 3, [0.76] * 3, [8.0] * 3, [5.0] * 3) is True
    assert V.match_rule([0.80] * 3, [0.70] * 3, [8.0] * 3, [5.0] * 3) is False      # 10 points apart
    assert V.match_rule([0.80] * 3, [0.80] * 3, [9.0] * 3, [4.0] * 3) is False      # factor 2.25
    assert V.match_rule([0.80] * 3, [None] * 3, [9.0] * 3, [4.0] * 3) is None


@pytest.mark.parametrize("on, off, h2, expected", [
    (V.PASS, V.WEAK, V.SUPPORTED, V.GO),
    (V.STRONG, V.FAIL, V.SUPPORTED, V.GO),
    (V.PASS, V.PASS, V.NOT_SUPPORTED, V.GO_H1),
    (V.PASS, V.FAIL, V.CONFOUNDED, V.GO_H1),
    (V.WEAK, V.PASS, V.REVERSED, V.STOP_INSPECT),
    (V.FAIL, V.STRONG, V.NOT_SUPPORTED, V.STOP_INSPECT),
    (V.FAIL, V.FAIL, V.NO_VERDICT, V.STOP),
    (V.PASS, V.PASS, V.SUPPORTED, V.NO_CLAIM),
    (V.WEAK, V.WEAK, V.NOT_SUPPORTED, V.NO_CLAIM),
    (V.NO_VERDICT, V.NO_VERDICT, V.NO_VERDICT, V.NO_CLAIM),
])
def test_decision_table(on, off, h2, expected):
    assert V.decision(on, off, h2) == expected


@pytest.mark.parametrize("on, nc, g1, key", [
    (V.PASS, V.STRONG, False, "pass/pass"),
    (V.PASS, V.WEAK, False, "pass/fail or weak"),
    (V.PASS, V.NO_VERDICT, True, "pass/no verdict (G1 fails)"),
    (V.FAIL, V.PASS, False, "fail/pass"),
    (V.FAIL, V.FAIL, False, "fail/fail"),
])
def test_third_arm_rows(on, nc, g1, key):
    assert V.third_arm(on, nc, g1) == V.THIRD_ARM[key]


def test_third_arm_no_row():
    assert V.third_arm(V.PASS, V.NO_VERDICT, False) == V.NO_ROW     # no verdict for a reason other than G1
    assert V.third_arm(V.WEAK, V.PASS, False) == V.NO_ROW


def load_report():
    spec = importlib.util.spec_from_file_location("report", ROOT / "scripts" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["report"] = mod                      # dataclasses look up their module by name
    spec.loader.exec_module(mod)
    return mod


def test_report_on_an_empty_root_writes_every_part(tmp_path: Path):
    out = tmp_path / "report.md"
    assert load_report().main(["--root", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text()
    for part in ("## 11.1", "## 11.2", "## 11.3", "### 1. Step 0", "### 12. Failed runs", "## 11.4"):
        assert part in text
    assert "Gate verdict:        NO CLAIM" in text and "not measured (" in text
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["verdict"]["gate"] == V.NO_CLAIM and summary["verdict"]["h2"] == V.NO_VERDICT


def test_report_stops_on_a_file_that_lacks_a_key(tmp_path: Path):
    (tmp_path / "step1").mkdir()
    (tmp_path / "step1" / "result.json").write_text("{}")
    with pytest.raises(RuntimeError, match="lacks the key env"):
        load_report().main(["--root", str(tmp_path), "--out", str(tmp_path / "report.md")])


ENV = {"python": "3.13.13", "torch": "2.9.0", "torchvision": "0.24.0", "timm": "1.0.31", "numpy": "2.5.3",
       "cuda_build": "12.8", "torch_build": "2.9.0+cu128", "platform": "Linux", "gpu": "test GPU"}
REC = {"env": ENV, "sim": {"horizon": 200}, "source": {"commit": "abc", "dirty": False}}
RATE = {"on": 0.8, "off": 0.3, "on_nc": 0.7}      # rotation_k success; controls and mean 0.1, native 0.9


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pt":
        torch.save(data, path)
    else:
        path.write_text(json.dumps(data))


def full_root(root: Path) -> None:
    """Every input of the report for 18 runs, with the answer GO."""
    probe = {"ridge_median_m": 0.05, "ridge_p90_m": 0.09, "mlp_median_m": 0.05, "mlp_p90_m": 0.09}
    write(root / "step0" / "choice.json", {f: {"backbone": b, "g": 4} for f, b in (("pusher", "dinov2"), ("gripper", "siglip"))})
    for f, b in (("pusher", "dinov2"), ("gripper", "siglip")):
        write(root / "step0" / f"{f}_{b}.json", {**REC, "form": f, "short": b,
                                                 "grids": {"4": {"box": probe, "robot": probe, "pass": True}}})
    write(root / "step1" / "result.json", {**REC, "pass": True,
                                           "rows": [{"form": "pusher", "seed": 0, "noise": 0.0, "success": 0.97, "pass": True}]})
    row = {"step": 500, "eval_success": 0.9, "participation": 6.0, "min_std": 0.2,
           **{k: 0.1 for k in ("q", "wm_b", "wm_w", "clone", "pi", "alpha", "wm_err_1", "wm_err_2", "wm_err_4")}}
    mode = {"success": 0.9, "low": 0.88, "high": 0.92, "episodes": 1536}
    name = {f: f"{f}_{b}" for f, b in (("pusher", "dinov2"), ("gripper", "siglip"))}
    for f in name:
        for arm in RATE:
            for s in (0, 1, 2):
                run = root / f"{name[f]}_{arm}_s{s}"
                write(run / "metrics.json", {"record": REC, "finished": True, "pass": True, "best": row, "final": row})
                write(run / "own_task.json", {"env": ENV, "record": REC, "pass": True,
                                              "modes": {m: mode for m in ("mean", "sample", "search")}})
    n = 200
    for arm, rate in RATE.items():
        pairs = [(f"{name['pusher']}_{arm}_s{i}", f"{name['gripper']}_{arm}_s{i}") for i in (0, 1, 2)]
        pairs += [(f"{name[f]}_{arm}_s{i}", f"{name[f]}_{arm}_s{j}") for f in name for i, j in ((0, 1), (1, 2), (0, 2))]
        for a, b in pairs:
            read = {k: {"median_m": 0.1, "p90_m": 0.2} for k in ("rotation_k4", "rotation_k31", "ridge", "whitened", "identity",
                                                                    "random", "shuffled_k4", "mean", "oracle", "native")}
            body = {"zw_box_r2": 0.9, "zw_robot_r2": 0.1, "zb_box_r2": 0.0, "zb_robot_r2": 0.9, "participation": 6.0,
                    "zw_box_error": {"median_m": 0.1}}
            ctrl = {"rotation": {"median_m": 0.3}}
            write(root / "align" / f"{a}__{b}.json", {
                "record": REC, "a": a, "b": b, "body": {"a": body, "b": body, "pair": {
                    "shared_paired": 3, "shared_reverse": 0, "spectrum": [1.0] * 32}},
                "position_read": {d: read for d in ("a_to_b", "b_to_a")},
                "value_read": {d: {k: {"rank_corr": 0.9, "best_agree": 0.8} for k in read} for d in ("a_to_b", "b_to_a")},
                "controls": {t: {d: ctrl for d in ("a_to_b", "b_to_a")} for t in ("raw", "untrained")},
                "scale": {"a_to_b": 1.0, "b_to_a": 1.0},
                "whitened_select_mse": {d: {"by_choice": {}, "dims": 16, "k": 2, "first_correlation": 0.96,
                                            "second_correlation": 0.9} for d in ("a_to_b", "b_to_a")}})
            for donor, rec in ((a, b), (b, a)):
                ep = lambda r, off=0: {"success": eps(r, n, off).bool(), "length": torch.full((n,), 100.0),
                                       "final_dist": torch.full((n,), 0.5), "first_dist": torch.linspace(1.0, 2.5, n)}
                maps = {"rotation_k4": ep(rate), "rotation_k31": ep(rate), "ridge": ep(rate), "whitened": ep(rate), "identity": ep(0.1, 3),
                        "random": ep(0.1, 7), "shuffled_k4": ep(0.1, 11), "mean": ep(0.1, 13), "oracle": ep(rate),
                        "native": ep(0.9)}
                write(root / "swap" / f"{donor}__to__{rec}.pt", {
                    "chosen_k": 4, "alias": {"rotation_k": "rotation_k4", "rotation": "rotation_k31", "shuffled": "shuffled_k4"},
                    "report": {"search": maps, "mean": maps}, "variant": None})
                write(root / "swap" / f"{donor}__to__{rec}.json", {
                    "record": {**REC, "ks": [4, 31], "maps": list(V_MAPS)}, "scale": 1.0, "variant": None})


V_MAPS = ("rotation_k", "rotation", "ridge", "whitened", "identity", "random", "shuffled", "mean", "oracle", "native")


def test_report_on_a_full_synthetic_root_gives_go(tmp_path: Path):
    full_root(tmp_path / "smoke")
    out = tmp_path / "report.md"
    assert load_report().main(["--root", str(tmp_path), "--smoke", "--out", str(out)]) == 0
    v = json.loads(out.with_suffix(".json").read_text())["verdict"]
    assert v == {"gate": V.GO, "h1_on": V.STRONG, "h1_off": V.WEAK, "h1_on_nc": V.STRONG,
                 "third_arm": V.THIRD_ARM["pass/pass"], "h2": V.SUPPORTED}


def test_report_stops_when_one_table_mixes_two_locks(tmp_path: Path):
    full_root(tmp_path / "smoke")
    path = tmp_path / "smoke" / "gripper_siglip_off_s2" / "metrics.json"
    data = json.loads(path.read_text())
    data["record"] = {**data["record"], "env": {**ENV, "torch": "2.8.0"}}
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match=r"gripper_siglip_off_s2/metrics.json.*torch: 2.9.0 against 2.8.0"):
        load_report().main(["--root", str(tmp_path), "--smoke", "--out", str(tmp_path / "report.md")])


def test_report_reads_whitened_unknown_maps_and_older_files(tmp_path: Path):
    root = tmp_path / "smoke"
    full_root(root)
    a, b = "pusher_dinov2_on_s0", "gripper_siglip_on_s0"
    swap = torch.load(root / "swap" / f"{a}__to__{b}.pt", weights_only=False)
    for mode in ("search", "mean"):                        # a map that the report does not know
        swap["report"][mode]["mystery"] = swap["report"][mode]["ridge"]
    torch.save(swap, root / "swap" / f"{a}__to__{b}.pt")
    old = root / "swap" / f"{b}__to__{a}.json"              # a swap file from before `whitened`
    meta = json.loads(old.read_text())
    meta["record"]["maps"] = [m for m in meta["record"]["maps"] if m != "whitened"]
    old.write_text(json.dumps(meta))
    al = root / "align" / f"{a}__{b}.json"
    js = json.loads(al.read_text())
    js["position_read"]["a_to_b"]["mystery"] = {"median_m": 0.1, "p90_m": 0.2}
    js["value_read"]["a_to_b"]["mystery"] = {"rank_corr": 0.5, "best_agree": 0.5}
    al.write_text(json.dumps(js))
    out = tmp_path / "report.md"
    assert load_report().main(["--root", str(tmp_path), "--smoke", "--out", str(out)]) == 0
    text = out.read_text()
    assert f"| on | {a} | {b} | whitened | 0.800 [" in text                  # table 6, with an interval
    assert f"| on | {a} | {b} | mystery | 0.800 [" in text                   # an extra row, table 6
    assert f"| on | {a} | {b} | mystery | mystery | 0.100 (0.200) |" in text  # an extra row, table 5
    assert f"| on | {b} | {a} | whitened | not measured (" in text
    assert "| 16 | 2 | 0.960 | 0.900 |" in text                              # the whitened choice, table 9
    v = json.loads(out.with_suffix(".json").read_text())["verdict"]
    assert v["gate"] == V.GO                                                   # no rule reads `whitened`


def test_p2_fails_for_an_arm_while_other_runs_are_missing(tmp_path: Path):
    root = tmp_path / "smoke"
    full_root(root)
    path = root / "pusher_dinov2_on_s1" / "metrics.json"
    data = json.loads(path.read_text())
    data.update({"pass": False, "best": {**data["best"], "participation": 3.1}})
    path.write_text(json.dumps(data))
    (root / "gripper_siglip_on_s2" / "metrics.json").unlink()
    out = tmp_path / "report.md"
    assert load_report().main(["--root", str(tmp_path), "--smoke", "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["preconditions"]["P2 on"]["pass"] is False
    assert "participation ratio 3.10" in summary["preconditions"]["P2 on"]["value"]
    assert summary["verdict"]["h1_on"] == V.NO_VERDICT and summary["verdict"]["h2"] == V.NO_VERDICT
    assert "P2 on fail" in out.read_text()
