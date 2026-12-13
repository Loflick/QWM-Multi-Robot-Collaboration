"""The option line of the scripts and the task choice at the edge (jev/design/KIT.md section 10)."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import common  # noqa: E402
from qwm.workshop import WorkshopConfig  # noqa: E402


def test_parse_opts_reads_typed_values():
    out = common.parse_opts(WorkshopConfig(), "task=deliver,num_crates=2,arena_half=4.0,layout=door")
    assert out == {"task": "deliver", "num_crates": 2, "arena_half": 4.0, "layout": "door"}


def test_parse_opts_names_the_valid_fields():
    with pytest.raises(ValueError, match=r"WorkshopConfig has no field 'num_crate'.*'num_crates'.*'task'"):
        common.parse_opts(WorkshopConfig(), "num_crate=2")
    with pytest.raises(ValueError, match=r"'num_crates' has no '='.*'task'"):
        common.parse_opts(WorkshopConfig(), "num_crates")
    with pytest.raises(ValueError, match="not a value of type int"):
        common.parse_opts(WorkshopConfig(), "num_crates=two")


@pytest.fixture
def workshop(monkeypatch):
    monkeypatch.setattr(common, "SIM", "workshop")
    monkeypatch.setenv("QWM_BODY", "omni")
    monkeypatch.delenv("QWM_ENV_OPTS", raising=False)

    def make(opts: str):
        monkeypatch.setenv("QWM_WS_OPTS", opts)
        return common.make_env(2, 0, False, device="cpu")

    return make


def test_make_env_builds_the_named_task(workshop):
    env = workshop("task=deliver,num_crates=2")
    assert env.task.name == "deliver" and env.num_crates == 2


@pytest.mark.parametrize(
    "opts, match",
    [
        ("task=nosuch", r"task must be one of \[.*'deliver'.*\], got 'nosuch'"),
        ("layout=maze", r"layout must be one of \['door', 'open'\]"),
        ("num_crates=4", "num_crates must be 1 to 3"),
        ("num_pillars=5", "num_pillars must be 0 to"),
        ("speed=2", r"WorkshopConfig has no field 'speed'.*'task'"),
    ],
)
def test_make_env_refuses_a_bad_option_with_the_valid_values(workshop, opts, match):
    with pytest.raises(ValueError, match=match):
        workshop(opts)
