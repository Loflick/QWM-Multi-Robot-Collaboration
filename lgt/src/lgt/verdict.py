"""The decision rules of PLAN.md section 10, and the bootstrap statistics that feed them.

Every function takes plain numbers or per-episode tensors. None or NaN marks a value that is not
measured or not defined; a rule with such an input gives NO_VERDICT. scripts/report.py reads the
files and calls these functions.
"""
from __future__ import annotations

# Rule P2: the participation ratio of z_w at the saved checkpoint. PLAN.md first said 4. It is 2
# since 2026-12-07 (PLAN.md section 15): a task that needs only the box position gives a ratio near 2.
MIN_PARTICIPATION = 2.0

import math
import statistics
from typing import Callable, Sequence

import torch
from torch import Tensor

from lgt.stats import RESAMPLES, bootstrap

NO_VERDICT = "no verdict"
PASS, STRONG, WEAK, FAIL = "pass", "strong pass", "weak", "fail"
SUPPORTED, REVERSED, NOT_SUPPORTED, CONFOUNDED = "supported", "reversed", "not supported", "confounded"
GO, GO_H1, STOP_INSPECT, STOP, NO_CLAIM = "GO", "GO WITH H1 ONLY", "STOP AND INSPECT", "STOP", "NO CLAIM"

# Thresholds of PLAN.md section 10. Success values are shares in [0, 1], so 5 points is 0.05.
PAIRS = 6
PASS_RETENTION, STRONG_RETENTION, FAIL_RETENTION = 0.5, 0.7, 0.25
FAIL_MIN_PAIRS = 4
POSITION_FACTOR = 2.0
MATCH_POINTS, MATCH_FACTOR = 0.05, 2.0
Q2_SHARE, Q3_RETENTION, Q4_POINTS = 0.20, 0.05, 0.03
BOOT_SEED = 0                      # every interval draws from a fresh generator with this seed

THIRD_ARM = {
    "pass/pass": "Prediction alone is enough. The shared teacher is not needed. This is the strongest form of H2.",
    "pass/fail or weak": "Transfer in arm on needs the shared teacher. Do not claim that prediction alone is the cause.",
    "pass/no verdict (G1 fails)": "The encoder does not learn the task without the cloning gradient. "
                                  "Nothing follows for H2.",
    "fail/pass": "The cloning gradient hurts the shared structure. Use on_nc as the main arm and repeat the H2 "
                 "comparison against an off_nc arm.",
    "fail/fail": "As section 10.4.",
}
NO_ROW = "no row of section 10.5 applies"


def known(*xs: object) -> bool:
    """True when no value is None or NaN."""
    return all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in xs)


def d_stat(m: Tensor) -> Tensor:
    """Columns: map, random, shuffled, mean. The best control is chosen again in every row."""
    return m[:, 0] - m[:, 1:].max(1).values


def retention_stat(m: Tensor) -> Tensor:
    """Columns: map, mean, native. NaN where success(native) equals success(mean)."""
    den = m[:, 2] - m[:, 1]
    return torch.where(den == 0, torch.nan, (m[:, 0] - m[:, 1]) / den)


def r_stat(m: Tensor) -> Tensor:
    """Columns: map, mean, native of arm on, then the same of arm off. PLAN.md 10.3."""
    return retention_stat(m[:, :3]) - retention_stat(m[:, 3:])


def first(m: Tensor) -> Tensor:
    return m[:, 0]


def interval(values: Tensor, stat: Callable[[Tensor], Tensor], resamples: int = RESAMPLES) -> tuple[float, float, float]:
    """Paired bootstrap over the episodes of one file: (point, low, high)."""
    return bootstrap(values, stat, torch.Generator().manual_seed(BOOT_SEED), resamples)


def stratified_interval(groups: Sequence[Tensor], stat: Callable[[Tensor], Tensor],
                        resamples: int = RESAMPLES) -> tuple[float, float, float]:
    """Interval of the mean of `stat` over groups. Each group [M, N_g] is resampled on its own
    episodes, so the draws of one group never mix with another group."""
    gen = torch.Generator().manual_seed(BOOT_SEED)
    point = sum(float(stat(g.float().mean(1)[None])[0]) for g in groups) / len(groups)
    draws = torch.zeros(resamples)
    for g in groups:
        g, n = g.float(), g.shape[1]
        for start in range(0, resamples, 500):
            idx = torch.randint(0, n, (min(500, resamples - start), n), generator=gen)
            draws[start:start + idx.shape[0]] += stat(g[:, idx].mean(-1).T)
    draws /= len(groups)
    return point, float(draws.quantile(0.025)), float(draws.quantile(0.975))


def h1(d_low: Sequence[float | None], retention: Sequence[float | None], position_ratio: Sequence[float | None]) -> str:
    """PLAN.md 10.2 for one arm. Inputs: one value for each of the 6 directed pairs. `d_low` is the
    low end of the interval of d; `position_ratio` is the position read of the map over native."""
    if len(d_low) != PAIRS or not known(*d_low, *retention, *position_ratio):
        return NO_VERDICT
    above = sum(x > 0 for x in d_low)
    med = statistics.median(retention)
    if above < FAIL_MIN_PAIRS or med < FAIL_RETENTION:
        return FAIL
    if above == PAIRS and med >= PASS_RETENTION and all(r <= POSITION_FACTOR for r in position_ratio):
        return STRONG if med >= STRONG_RETENTION else PASS
    return WEAK


def is_pass(v: str) -> bool:
    return v in (PASS, STRONG)


def match_rule(search_on: Sequence[float | None], search_off: Sequence[float | None],
               part_on: Sequence[float | None], part_off: Sequence[float | None]) -> bool | None:
    """PLAN.md step 3 for one form: mean search success within 5 points, mean participation ratio
    within a factor of 2. None when an input is missing."""
    if not (search_on and search_off and part_on and part_off) or not known(*search_on, *search_off, *part_on, *part_off):
        return None
    mean = statistics.fmean
    lo, hi = sorted((mean(part_on), mean(part_off)))
    return abs(mean(search_on) - mean(search_off)) <= MATCH_POINTS and hi <= MATCH_FACTOR * lo


def h2(preconditions: bool | None, match: bool | None, r_search: Sequence[float | None],
       r_mean: Sequence[float | None], r_k4: Sequence[float | None], low: float | None, high: float | None) -> str:
    """PLAN.md 10.3. `preconditions` is P2 and P3 for arms on and off; `match` is the match rule
    for both forms; `low`, `high` is the interval of the mean of r over the pairs (search)."""
    if preconditions is not True or match is None:
        return NO_VERDICT
    if match is False:
        return CONFOUNDED
    rs = (*r_search, *r_mean, *r_k4)
    if not all(len(x) == PAIRS for x in (r_search, r_mean, r_k4)) or not known(*rs, low, high):
        return NO_VERDICT
    if all(r > 0 for r in rs) and low > 0:
        return SUPPORTED
    if all(r < 0 for r in rs) and high < 0:
        return REVERSED
    return NOT_SUPPORTED


def decision(on: str, off: str, hyp2: str) -> str:
    """PLAN.md 10.4. A strong pass counts as a pass."""
    if is_pass(on) and off in (FAIL, WEAK) and hyp2 == SUPPORTED:
        return GO
    if is_pass(on) and is_pass(off) and hyp2 == NOT_SUPPORTED:
        return GO_H1
    if is_pass(on) and hyp2 == CONFOUNDED:
        return GO_H1
    if on in (FAIL, WEAK) and is_pass(off) and hyp2 in (REVERSED, NOT_SUPPORTED):
        return STOP_INSPECT
    if on == FAIL and off == FAIL:
        return STOP
    return NO_CLAIM


def third_arm(on: str, nc: str, nc_g1_failed: bool) -> str:
    """PLAN.md 10.5. `nc_g1_failed` is true when arm on_nc has no verdict because rule G1 failed."""
    if is_pass(on):
        if is_pass(nc):
            return THIRD_ARM["pass/pass"]
        if nc in (FAIL, WEAK):
            return THIRD_ARM["pass/fail or weak"]
        if nc == NO_VERDICT and nc_g1_failed:
            return THIRD_ARM["pass/no verdict (G1 fails)"]
    if on == FAIL and is_pass(nc):
        return THIRD_ARM["fail/pass"]
    if on == FAIL and nc == FAIL:
        return THIRD_ARM["fail/fail"]
    return NO_ROW


def within(a: float | None, b: float | None, tol: float, relative: bool = False) -> bool | None:
    """|a - b| <= tol, or <= tol * |b| when `relative`. None when an input is missing."""
    if not known(a, b):
        return None
    return abs(a - b) <= (tol * abs(b) if relative else tol)


def median(xs: Sequence[float | None]) -> float | None:
    return statistics.median(xs) if xs and known(*xs) else None
