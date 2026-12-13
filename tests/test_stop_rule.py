"""Tests of the stop rule of a training (jev/LABELS.md section 10.4)."""

import pytest

from qwm.evaluate import is_flat


def test_a_curve_with_fewer_than_two_windows_is_not_flat():
    assert not is_flat([0.9] * 5, window=3, gain=0.01)


def test_a_curve_that_rises_is_not_flat():
    assert not is_flat([0.5, 0.5, 0.5, 0.6, 0.6, 0.6], window=3, gain=0.01)


def test_a_curve_that_rises_less_than_the_gain_is_flat():
    assert is_flat([0.80, 0.82, 0.81, 0.81, 0.82, 0.82], window=3, gain=0.01)


def test_a_curve_that_falls_is_flat():
    assert is_flat([0.9, 0.9, 0.8, 0.8], window=2, gain=0.01)


def test_only_the_last_two_windows_count():
    assert is_flat([0.0, 0.0, 0.9, 0.9, 0.9, 0.9], window=2, gain=0.01)


def test_a_curve_with_no_success_is_not_flat():
    assert not is_flat([0.0] * 8, window=2, gain=0.01)


def test_a_curve_at_or_below_the_least_success_is_not_flat():
    assert not is_flat([0.3] * 4, window=2, gain=0.01, least=0.3)
    assert not is_flat([0.2] * 4, window=2, gain=0.01, least=0.3)
    assert is_flat([0.4] * 4, window=2, gain=0.01, least=0.3)


def test_a_window_of_zero_is_an_error():
    with pytest.raises(ValueError):
        is_flat([0.5, 0.5], window=0, gain=0.01)
