"""The loss of `consolidate.py --soft`. It needs no GPU and no robot."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
from brain import loss  # noqa: E402
from consolidate import CUT, Named, distance, firm, learners  # noqa: E402
from lessons import label  # noqa: E402


def goal_of(teacher, soft: bool):
    labels = torch.stack([torch.from_numpy(label(y.numpy())) for y in teacher])
    return torch.cat([labels, teacher if soft else torch.full_like(teacher, float("nan"))], 1)


def test_a_sample_of_the_old_practice_keeps_the_loss_of_the_practice():
    torch.manual_seed(0)
    out, teacher = torch.randn(5, 10), torch.randn(5, 10) * 3
    goal = goal_of(teacher, soft=False)
    assert torch.allclose(distance(out, goal), loss(out, goal[:, :10]))


def test_the_output_of_the_teacher_itself_costs_nothing():
    torch.manual_seed(1)
    teacher = torch.randn(5, 10) * 2
    teacher[:, 1] = 3.0                  # the hand is in use, so the hand counts
    out = teacher.clone()
    out[:, 4:6] = out[:, 4:6] / out[:, 4:6].norm(dim=1, keepdim=True)  # a label has a heading of the length 1
    assert distance(out, goal_of(teacher, soft=True)).abs().max() < 1e-5


def test_an_output_just_below_the_bar_of_the_press_costs_more_than_the_label_says():
    teacher = torch.zeros(2, 10)
    teacher[:, 1], teacher[:, 4] = 3.0, 1.0
    teacher[0, 9], teacher[1, 9] = 4.0, 1.5          # one press above the bar, one moment just below it
    out = teacher.clone()
    out[:, 9] = 1.5
    cost = distance(out, goal_of(teacher, soft=True))
    assert cost[0] > 1.5 and cost[1] < 1e-5


def test_an_output_beyond_the_cut_on_the_side_of_the_teacher_costs_nothing():
    teacher = torch.zeros(2, 10)
    teacher[:, 1], teacher[:, 4] = 3.0, 1.0
    teacher[0, 9], teacher[1, 9] = CUT + 3, -CUT - 3
    out = teacher.clone()
    out[0, 9], out[1, 9] = CUT + 9, -CUT - 1
    assert distance(out, goal_of(teacher, soft=True)).abs().max() < 1e-5
    out[1, 9] = -CUT + 2                             # not as sure as the cut: this costs
    assert distance(out, goal_of(teacher, soft=True))[1] > 1


def test_the_name_of_the_routine_stands_before_each_text_of_the_student():
    seen = []

    class Brain:
        def eval(self):
            seen.append("eval")

        def __call__(self, pictures, texts, states):
            seen.append(texts)
            return "out"

    student = Named(Brain(), "Routine A. ")
    assert student.eval() is student
    assert student("p", ["Step 1. Heard: nothing.", "Step 2. Heard: nothing."], "s") == "out"
    assert seen == ["eval", ["Routine A. Step 1. Heard: nothing.", "Routine A. Step 2. Heard: nothing."]]


def test_a_command_of_the_program_costs_nothing_for_an_output_beyond_the_cut_and_much_for_one_below_the_bar():
    told = np.array([0, 1, 0.1, 0.2, 1, 0, 0.3, -0.2, 0.25, 1], np.float32)
    goal = torch.from_numpy(np.concatenate([told, firm(told)]))[None]
    sure = torch.from_numpy(firm(told))[None].clone()
    sure[0, [0, 1, 9]] *= 1.5
    assert distance(sure, goal).item() == pytest.approx(0.0, abs=1e-6)
    unsure = sure.clone()
    unsure[0, 9] = 1.0                   # above 0 and below the bar of the press: the label alone asks for little more
    assert distance(unsure, goal).item() > 4.0
    assert list(label(firm(told))) == pytest.approx(list(told))


def test_the_rate_rises_then_stays_or_falls_to_zero():
    from consolidate import pace
    assert pace(0, 3600, False) == 1 / 30 and pace(29, 3600, False) == 1.0 and pace(3599, 3600, False) == 1.0
    assert pace(1800, 3600, True) == 0.5 and 0 < pace(3599, 3600, True) < 0.001


def test_the_mean_follows_the_weights_and_swaps_with_them():
    import torch
    from consolidate import Mean
    weight = torch.nn.Parameter(torch.zeros(3))
    mean = Mean([weight], 0.5)
    weight.data.fill_(4.0)
    mean.step()                                   # the first step keeps 1 part of 10 of the start
    assert torch.allclose(mean.mean[0], torch.full((3,), 3.6))
    mean.mean[0].fill_(0.0)
    mean.steps = 100                              # later the mean keeps its own share: half of the way from 0 to 4
    mean.step()
    assert mean.mean[0].tolist() == [2.0] * 3
    mean.swap()
    assert weight.tolist() == [2.0] * 3 and mean.mean[0].tolist() == [4.0] * 3
    mean.swap()
    assert weight.tolist() == [4.0] * 3 and mean.mean[0].tolist() == [2.0] * 3


def test_the_round_with_the_most_touches_is_kept_and_the_later_of_equal_rounds_wins():
    from consolidate import pick
    assert pick([40]) == 0 and pick([40, 90, 60]) == 1 and pick([40, 90, 90, 10]) == 2


def small_brain(count: int = 4):
    """A brain with the parts that `learners` reads: layers of a text model, a state layer, and a head."""
    brain = torch.nn.Module()
    brain.body = torch.nn.Module()
    brain.body.language_model = torch.nn.Module()
    brain.body.language_model.embed = torch.nn.Linear(2, 2)
    brain.body.language_model.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(count))
    brain.state = torch.nn.Linear(2, 2)
    brain.head = torch.nn.Linear(2, 2)
    return brain


def test_the_layers_of_still_do_not_learn_and_each_other_part_learns():
    brain = small_brain()
    groups = learners(brain, "all", 4, None, [2, 3])
    layers = brain.body.language_model.layers
    assert [all(q.requires_grad for q in block.parameters()) for block in layers] == [True, True, False, False]
    assert all(q.requires_grad for part in (brain.body.language_model.embed, brain.state, brain.head) for q in part.parameters())
    learned = {id(q) for group in groups for q in group["params"]}
    assert not learned & {id(q) for block in layers[2:] for q in block.parameters()}
    assert len(learned) == 2 * (1 + 2 + 2)                       # the embedding, two layers, the state layer, the head


def test_without_still_each_layer_learns_as_before():
    brain = small_brain()
    groups = learners(brain, "all", 4, None)
    assert all(q.requires_grad for q in brain.parameters())
    assert sum(len(group["params"]) for group in groups) == len(list(brain.parameters()))


@pytest.mark.parametrize("still", [[3, 2], [-1, 2], [0, 4]])
def test_a_block_of_still_outside_the_model_stops_the_script(still):
    with pytest.raises(SystemExit, match="--still"):
        learners(small_brain(), "all", 4, None, still)
