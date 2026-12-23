"""Tests for humanoid/moved.py on tiny made-up state dicts."""
import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
import moved  # noqa: E402

Q = "body.language_model.layers.0.self_attn.q_proj.weight"
DOWN = "body.language_model.layers.1.mlp.down_proj.weight"
HEAD = "head.0.bias"


def run(tmp_path, monkeypatch, students: dict) -> dict:
    """Save a base and the students, run moved.main, and return the JSON result."""
    monkeypatch.setattr(moved, "available", lambda: 100.0)
    torch.manual_seed(0)
    base = {Q: torch.randn(4, 6), DOWN: torch.randn(5, 3), HEAD: torch.ones(3), "body.visual.x": torch.ones(2)}
    torch.save(base, tmp_path / "base.pt")
    paths = []
    for name, change in students.items():
        sd = {k: v.clone() + change.get(k, 0) for k, v in base.items() if not k.startswith("body.visual")}
        torch.save(sd, tmp_path / f"{name}.pt")
        paths.append(str(tmp_path / f"{name}.pt"))
    out = tmp_path / "out.json"
    moved.main(["--load", str(tmp_path / "base.pt"), "--weights", *paths, "--out", str(out)])
    return json.loads(out.read_text())


def test_place_parses_layer_and_kind():
    assert moved.place(Q) == ("layer00", "self_attn.q_proj.weight")
    assert moved.place("body.language_model.layers.13.mlp.up_proj.weight") == ("layer13", "mlp.up_proj.weight")
    assert moved.place("state.1.weight") == ("state", "state.1.weight")
    assert moved.place("body.language_model.embed_tokens.weight") == ("embed_tokens", "embed_tokens.weight")


def test_ratio_rank_and_grouping(tmp_path, monkeypatch):
    rank1 = torch.outer(torch.arange(1.0, 5.0), torch.ones(6)) * 0.1
    r = run(tmp_path, monkeypatch, {"a": {Q: rank1}})["students"]["a"]
    t = r["tensors"][Q]
    torch.manual_seed(0)
    q_base = torch.randn(4, 6)
    assert t["ratio"] == pytest.approx(rank1.norm().item() / q_base.norm().item(), rel=1e-5)
    assert t["stable_rank"] == pytest.approx(1.0, rel=1e-4)
    assert t["k90"] == 1
    assert t["changed"] == 24
    assert sorted(r["unchanged"]) == sorted([DOWN, HEAD])
    assert r["groups"]["layer00"]["share"] == pytest.approx(1.0)
    assert r["groups"]["layer01"]["share"] == 0.0
    assert r["kinds"]["self_attn.q_proj.weight"]["ratio"] == pytest.approx(t["ratio"], rel=1e-5)
    assert set(r["groups"]) == {"layer00", "layer01", "head", "all"}


def test_layer_ratio_and_share_over_all_tensors(tmp_path, monkeypatch):
    change = {Q: torch.full((4, 6), 0.5), HEAD: torch.full((3,), 2.0)}
    r = run(tmp_path, monkeypatch, {"a": change})["students"]["a"]
    total = 0.5**2 * 24 + 4.0 * 3
    assert r["groups"]["head"]["share"] == pytest.approx(12.0 / total, rel=1e-5)
    assert r["groups"]["head"]["ratio"] == pytest.approx(math.sqrt(12.0 / 3.0), rel=1e-5)


def test_pair_cosine(tmp_path, monkeypatch):
    d = torch.randn(4, 6)
    e = torch.randn(5, 3)
    res = run(tmp_path, monkeypatch, {"a": {Q: d, DOWN: e}, "b": {Q: d, DOWN: -e}, "c": {Q: -d}})
    pairs = res["pairs"]
    assert pairs["a|b"]["tensors"][Q] == pytest.approx(1.0, abs=1e-5)
    assert pairs["a|b"]["tensors"][DOWN] == pytest.approx(-1.0, abs=1e-5)
    assert pairs["a|c"]["tensors"][Q] == pytest.approx(-1.0, abs=1e-5)
    assert DOWN not in pairs["a|c"]["tensors"]
    assert pairs["a|b"]["groups"]["layer00"]["cos"] == pytest.approx(1.0, abs=1e-5)
    assert pairs["a|b"]["groups"]["layer01"]["cos"] == pytest.approx(-1.0, abs=1e-5)
    expected = -d.norm().item() / math.sqrt(d.norm().item() ** 2 + e.norm().item() ** 2)
    assert pairs["a|c"]["groups"]["all"]["cos"] == pytest.approx(expected, rel=1e-4)


def test_refuses_when_result_exists(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("keep")
    monkeypatch.setattr(moved, "available", lambda: 100.0)
    with pytest.raises(SystemExit, match="exists.*Nothing ran"):
        moved.main(["--load", str(tmp_path / "base.pt"), "--weights", str(tmp_path / "a.pt"), "--out", str(out)])
    assert out.read_text() == "keep"


def test_refuses_when_memory_is_low(tmp_path, monkeypatch):
    for name in ("base", "a"):
        torch.save({HEAD: torch.ones(3)}, tmp_path / f"{name}.pt")
    monkeypatch.setattr(moved, "available", lambda: 2.0)
    with pytest.raises(SystemExit, match="GiB.*Nothing ran"):
        moved.main(["--load", str(tmp_path / "base.pt"), "--weights", str(tmp_path / "a.pt"),
                    "--out", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()
