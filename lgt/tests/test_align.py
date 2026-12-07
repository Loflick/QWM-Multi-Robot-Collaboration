"""Tests of the maps of PLAN.md section 5.7 and of the record checks of pairs.py. PLAN.md section 8."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict

import pytest
import torch

from lgt import align as M
from lgt.lock import check_environment
from lgt.nets import Nets
from lgt.record import ROOT
from lgt.sim import SimConfig


def orthogonal(dim: int, gen: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def test_rotation_recovers_known_map():
    gen = torch.Generator().manual_seed(0)
    rot = orthogonal(32, gen)
    z_a = torch.randn(500, 32, generator=gen, dtype=torch.float64) + 1.0
    clean = 0.5 + 1.7 * z_a @ rot.T
    z_b = clean + 0.01 * torch.randn(500, 32, generator=gen, dtype=torch.float64)
    m = M.fit_rotation(z_a, z_b)
    assert abs(m["scale"] - 1.7) < 0.01
    assert torch.allclose(m["w"].double() / m["scale"], rot.T, atol=1e-2)
    mapped = M.apply(m, lambda x: x, z=z_a.float()).double()
    assert float((mapped - clean).norm() / clean.norm()) < 0.01


def test_rank_k_keeps_only_shared():
    gen = torch.Generator().manual_seed(1)
    n = 4000
    shared = torch.randn(n, 3, generator=gen, dtype=torch.float64)
    own_a = torch.randn(n, 5, generator=gen, dtype=torch.float64)
    own_b = torch.randn(n, 5, generator=gen, dtype=torch.float64)
    q_a, q_b = orthogonal(8, gen), orthogonal(8, gen)
    z_a, z_b = torch.cat((shared, own_a), 1) @ q_a.T, torch.cat((shared, own_b), 1) @ q_b.T

    def coords(k: int) -> torch.Tensor:
        m = M.fit_rotation(z_a, z_b, k)
        return (M.apply(m, lambda x: x, z=z_a.float()).double() - m["mu_out"].double()) @ q_b

    c = coords(3)
    assert float(c[:, 3:].var(0).max()) < 0.01 * float(c[:, :3].var(0).min())
    fit = shared @ torch.linalg.lstsq(shared, c[:, :3]).solution        # the shared part explains the output
    assert float(((c[:, :3] - fit) ** 2).sum() / (c[:, :3] ** 2).sum()) < 0.01
    assert float(coords(8)[:, 3:].var(0).max()) > 0.5       # the full map carries the own parts too


def test_mapped_latent_is_normalized():
    gen = torch.Generator().manual_seed(2)
    norm = Nets(4).norm_w
    z_a = norm(3 * torch.randn(300, 32, generator=gen) + 1)
    z_b = norm(torch.randn(300, 32, generator=gen) @ torch.randn(32, 32, generator=gen))
    pose = torch.randn(300, 3, generator=gen)
    maps = {f"rotation_k{k}": M.fit_rotation(z_a, z_b, k) for k in M.KS}
    perm = torch.randperm(300, generator=gen)
    maps.update({f"shuffled_k{k}": M.shuffled(z_a, z_b, k, perm) for k in M.KS})
    maps["ridge"], _ = M.select_ridge(z_a[:200], z_b[:200], z_a[200:], z_b[200:], norm)
    maps.update(identity=M.identity(32), random=M.random(z_a, z_b, gen), mean=M.mean(z_b),
                oracle=M.oracle(pose, z_b, gen, steps=50))
    raw_mean = M.apply(maps["mean"], lambda x: x, z=z_a)
    assert float(raw_mean.var(-1, unbiased=False).max()) < 0.5          # before the norm it is not normalized
    for name, m in maps.items():
        out = M.apply(m, norm, z=z_a, pose=pose)
        assert out.shape == (300, 32), name
        assert float(out.mean(-1).abs().max()) < 1e-4, name
        assert torch.allclose(out.var(-1, unbiased=False), torch.ones(300), atol=1e-2), name


def pairs_main():
    spec = importlib.util.spec_from_file_location("pairs_script", ROOT / "scripts" / "pairs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def make_run(path, form: str, backbone: str, seed: int, env: dict | None = None, sim: dict | None = None):
    rec = {"env": env or check_environment(), "sim": sim or asdict(SimConfig()), "form": form, "backbone": backbone,
           "g": 4, "pca_sha256": "unused", "arm": "on", "seed": seed}
    path.mkdir(parents=True)
    torch.save({"nets": Nets(4).state_dict(), "record": rec}, path / "best.pt")
    return str(path)


def test_record_mismatch_raises(tmp_path):
    a = make_run(tmp_path / "pusher_dinov2_on_s0", "pusher", "dinov2", 0)
    b = make_run(tmp_path / "gripper_siglip_on_s0", "gripper", "siglip", 0, sim={**asdict(SimConfig()), "horizon": 100})
    with pytest.raises(RuntimeError, match="different SimConfig .horizon: 200 against 100"):
        pairs_main()(["--a", a, "--b", b, "--smoke", "--root", str(tmp_path)])


def test_run_records_must_share_lock(tmp_path):
    env = check_environment()
    a = make_run(tmp_path / "pusher_dinov2_on_s0", "pusher", "dinov2", 0)
    b = make_run(tmp_path / "gripper_siglip_on_s0", "gripper", "siglip", 0, env={**env, "torch": "2.8.0"})
    with pytest.raises(RuntimeError, match=f"different environments .torch: {env['torch']} against 2.8.0"):
        pairs_main()(["--a", a, "--b", b, "--smoke", "--root", str(tmp_path)])


def test_cross_form_pair_needs_two_backbones(tmp_path):
    a = make_run(tmp_path / "pusher_dinov2_on_s0", "pusher", "dinov2", 0)
    b = make_run(tmp_path / "gripper_dinov2_on_s0", "gripper", "dinov2", 0)
    with pytest.raises(RuntimeError, match="must not share a backbone"):
        pairs_main()(["--a", a, "--b", b, "--smoke", "--root", str(tmp_path)])


# ---- Tests added after the numeric review: each map must fail its test when it is wrong ----------

def _latents(n: int, gen: torch.Generator) -> torch.Tensor:
    return torch.nn.functional.layer_norm(torch.randn(n, 32, generator=gen) @ torch.randn(32, 32, generator=gen), (32,))


def test_ridge_recovers_known_map():
    from lgt import align as M
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(2000, 32, generator=gen)
    w = torch.randn(32, 32, generator=gen)
    b = a @ w + 0.01 * torch.randn(2000, 32, generator=gen)
    m = M.fit_ridge(a, b, 0.01)
    assert torch.allclose(m["w"], w, atol=0.02)                 # the direction is A to B, not B to A


def test_random_is_orthogonal_on_zero_mean_subspace_and_keeps_means():
    from lgt import align as M
    gen = torch.Generator().manual_seed(1)
    a, b = _latents(500, gen), _latents(500, gen)
    m = M.random(a, b, gen)
    r = m["w"] / m["scale"]
    ones = torch.ones(32)
    assert torch.allclose(r @ ones, torch.zeros(32), atol=1e-5) and torch.allclose(ones @ r, torch.zeros(32), atol=1e-5)
    basis = M.zero_mean_basis(32).float()
    inner = basis.T @ r @ basis
    assert torch.allclose(inner @ inner.T, torch.eye(31), atol=1e-4)
    assert torch.allclose(m["mu_out"], b.mean(0), atol=1e-5) and torch.allclose(m["mu_in"], a.mean(0), atol=1e-5)
    assert not torch.allclose(r, torch.eye(32), atol=0.1)       # it is not the identity


def test_shuffled_differs_from_rotation_k():
    from lgt import align as M
    gen = torch.Generator().manual_seed(2)
    a = _latents(800, gen)
    b = torch.nn.functional.layer_norm(a @ torch.linalg.qr(torch.randn(32, 32, generator=gen))[0], (32,))
    perm = torch.randperm(800, generator=gen)
    fit, shuf = M.fit_rotation(a, b, 4), M.shuffled(a, b, 4, perm)
    assert torch.allclose(shuf["mu_out"], fit["mu_out"])        # the same means
    assert (shuf["w"] - fit["w"]).norm() > 0.5 * fit["w"].norm()  # a different map: the pairs carry the map


def test_canonical_correlations_count_shared_directions():
    from lgt.probe import canonical_correlations
    gen = torch.Generator().manual_seed(3)
    shared = torch.randn(4000, 3, generator=gen)
    mix = lambda own: torch.nn.functional.layer_norm(
        torch.cat((shared, own), 1) @ torch.randn(8, 32, generator=gen), (32,))
    a, b = mix(torch.randn(4000, 5, generator=gen)), mix(torch.randn(4000, 5, generator=gen))
    cc = canonical_correlations(a[:3000], b[:3000], a[3000:], b[3000:])
    assert int((cc > 0.9).sum()) == 3


def test_whitened_map_handles_unequal_gains_where_rotation_fails():
    """Two spaces share 2 directions with different gains and each has loud directions of its
    own. The whitened map carries the shared part; the plain rank-2 rotation does not."""
    from lgt import align as M
    gen = torch.Generator().manual_seed(4)
    n = 4000
    shared = torch.randn(n, 2, generator=gen)
    qa = torch.linalg.qr(torch.randn(32, 32, generator=gen))[0]
    qb = torch.linalg.qr(torch.randn(32, 32, generator=gen))[0]
    # A: weak shared signal next to loud own directions. B: the shared signal dominates.
    a = torch.cat((0.3 * shared * torch.tensor([1.0, 3.0]), 2.0 * torch.randn(n, 4, generator=gen)), 1) @ qa[:6]
    b = torch.cat((shared * torch.tensor([2.0, 0.5]), 0.05 * torch.randn(n, 2, generator=gen)), 1) @ qb[:4]
    target = (b - b.mean(0))[3000:]
    plain = lambda x: x                                           # no LayerNorm: the test is on the map alone
    err = lambda m: float(((M.apply(m, plain, z=a[3000:]) - m["mu_out"] - target) ** 2).mean() / (target ** 2).mean())
    whitened, _ = M.select_whitened(a[:3000], b[:3000], a[3000:], b[3000:], plain)
    assert err(whitened) < 0.05
    assert err(M.fit_rotation(a[:3000], b[:3000], 2)) > 0.3
