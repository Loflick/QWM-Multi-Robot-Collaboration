"""Version and weight checks. PLAN.md sections 5.3, 7.1 and 8."""
from __future__ import annotations

import json

import huggingface_hub
import pytest
import timm

from lgt import lock


def test_environment_matches_pins() -> None:
    record = lock.check_environment()
    assert set(lock.pins()) <= set(record)


def test_version_mismatch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lock, "pins", lambda: {"torch": "0.0.1"})
    with pytest.raises(RuntimeError, match=r"torch: installed .*, pinned 0\.0\.1"):
        lock.check_environment()


def test_weight_hash_mismatch_raises(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    name = next(iter(json.loads(lock.BACKBONE_LOCK.read_text())))
    fake = tmp_path / "model.safetensors"
    fake.write_bytes(b"not the pinned weights")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(fake))

    def no_model(*a, **k):
        raise AssertionError("load_backbone built a model from weights with a wrong hash")

    monkeypatch.setattr(timm, "create_model", no_model)
    with pytest.raises(RuntimeError, match="SHA-256"):
        lock.load_backbone(name)
    with pytest.raises(ValueError):
        lock.load_backbone("not_a_backbone")
