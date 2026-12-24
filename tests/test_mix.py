"""The brain from parts of saved students: the mean, the groups that get it, and the refusals."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
from mix import main, mix  # noqa: E402

LOW, HIGH, HEAD = "body.language_model.layers.3.mlp.down_proj.weight", "body.language_model.layers.23.mlp.down_proj.weight", "head.weight"


def brain(value: float) -> dict:
    return {LOW: torch.full((2, 2), value), HIGH: torch.full((2, 2), value), HEAD: torch.full((2,), value)}


def test_the_mean_of_two_students_is_in_each_tensor():
    out = mix(brain(0.0), [brain(2.0), brain(4.0)], set())
    assert all((t == 3.0).all() for t in out.values())


def test_only_the_named_groups_get_the_mean():
    out = mix(brain(0.0), [brain(2.0), brain(4.0)], {"layer23", "head"})
    assert (out[LOW] == 0.0).all() and (out[HIGH] == 3.0).all() and (out[HEAD] == 3.0).all()


def test_a_scale_keeps_that_share_of_the_change():
    out = mix(brain(1.0), [brain(3.0), brain(5.0)], {"head"}, 0.5)
    assert (out[HEAD] == 2.5).all() and (out[LOW] == 1.0).all()


def test_the_script_refuses_a_scale_of_zero(tmp_path):
    for name, value in (("base", 0.0), ("a", 2.0)):
        torch.save(brain(value), tmp_path / f"{name}.pt")
    with pytest.raises(SystemExit, match="--scale is 0.0"):
        main(["--load", str(tmp_path / "base.pt"), "--weights", str(tmp_path / "a.pt"), "--scale", "0", "--out", str(tmp_path / "new.pt")])
    assert not (tmp_path / "new.pt").exists()


def test_a_group_with_no_tensor_is_refused():
    with pytest.raises(ValueError, match="layer07"):
        mix(brain(0.0), [brain(2.0)], {"layer07"})


def test_students_with_other_tensors_are_refused():
    other = brain(1.0)
    del other[HEAD]
    with pytest.raises(ValueError, match="student 2"):
        mix(brain(0.0), [brain(2.0), other], set())


def test_the_script_writes_the_file_and_keeps_an_existing_one(tmp_path):
    for name, value in (("base", 0.0), ("a", 2.0), ("b", 4.0)):
        torch.save(brain(value), tmp_path / f"{name}.pt")
    args = ["--load", str(tmp_path / "base.pt"), "--weights", str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), "--out", str(tmp_path / "new.pt")]
    main(args)
    assert (torch.load(tmp_path / "new.pt", weights_only=True)[HEAD] == 3.0).all() and not (tmp_path / "new.pt.part").exists()
    with pytest.raises(SystemExit, match="exists"):
        main(args)


def test_a_student_with_another_shape_or_a_tensor_that_the_brain_lacks_is_refused():
    wide = brain(2.0)
    wide[HEAD] = torch.full((1,), 2.0)             # it would broadcast with no error
    with pytest.raises(ValueError, match="student 2 has"):
        mix(brain(0.0), [brain(2.0), wide], set())
    low = {**brain(2.0), "body.language_model.layers.3.mlp.down_proj.up": torch.zeros(2, 1)}
    with pytest.raises(ValueError, match="lacks"):
        mix(brain(0.0), [low], set())
