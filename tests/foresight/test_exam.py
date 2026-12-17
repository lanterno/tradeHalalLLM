"""The exam must see skill that is there, none where there is none, and never the future."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from halal_trader.agent.ideas import buyable
from halal_trader.foresight import exam
from halal_trader.foresight.formula import BadFormula, Language
from halal_trader.foresight.machine import judge
from tests.agent._support import panel

ALL = (date(2020, 1, 1), date(2030, 1, 1))


def _language(p):  # type: ignore[no-untyped-def]
    fields = {f: p.feature(f) for f in ("ret_1", "ret_5", "ret_20", "volume_ratio")}
    return Language(fields | {"close": p.close}, buyable(p), p.sectors)


def test_random_walks_teach_nothing_and_the_answer_itself_scores_full_marks() -> None:
    p = panel()
    results = exam.outcomes(p, 5)
    luck = exam.examine(p, p.feature("ret_5"), 5, ALL)
    sure = exam.examine(p, results, 5, ALL)
    assert luck is not None and not luck.passed and abs(luck.rank_corr) < 0.05
    assert sure is not None and sure.passed and sure.rank_corr == pytest.approx(1.0, abs=1e-3)


def test_the_top_ten_pays_to_trade_and_a_ranking_that_never_changes_pays_once() -> None:
    p = panel()
    still = np.repeat(np.arange(len(p.symbols), dtype=np.float32)[:, None], len(p.days), axis=1)
    restless = still.copy()
    restless[:, ::2] *= -1
    flat = exam.outcomes(p, 5) * np.float32(1e-9)  # nothing to win: only the costs are left
    kept = exam.examine(p, still, 5, ALL, results=flat)
    turned = exam.examine(p, restless, 5, ALL, results=flat)
    assert kept is not None and turned is not None
    assert -0.01 < kept.top_vs_halal_pct < 0
    assert turned.top_vs_halal_pct == pytest.approx(-0.2, abs=0.01)


def test_an_outcome_that_ends_in_the_next_period_is_not_used() -> None:
    p = panel()
    end = p.days[400]
    results = exam.outcomes(p, 20)
    spoiled = results.copy()
    spoiled[:, 381:] = np.random.default_rng(1).normal(size=spoiled[:, 381:].shape)
    period = (p.days[0], end)
    scores = p.feature("ret_20")
    assert exam.examine(p, scores, 20, period, results=results) == exam.examine(
        p, scores, 20, period, results=spoiled
    )


def test_the_entry_is_the_next_open() -> None:
    p = panel(days=100)
    p.open[0, 51] = p.close[0, 50] * 2  # the jump came before anyone could buy
    plain = p.close[0, 55] / p.open[0, 51] - 1
    others = [p.close[i, 55] / p.open[i, 51] - 1 for i in range(40)]
    assert exam.outcomes(p, 5)[0, 50] == pytest.approx(plain - np.mean(others), abs=1e-4)


def test_the_bar_rises_with_every_try() -> None:
    assert exam.needed(0) == pytest.approx(1.96, abs=0.01)
    assert exam.needed(99) > 3.4


def test_no_formula_can_see_tomorrow() -> None:
    """Change everything after a day: nothing a formula says up to that day may move."""
    p, q = panel(), panel()
    for name in ("open", "high", "low", "close"):
        getattr(q, name)[:, 600:] *= np.float32(3)
    q.volume[:, 600:] *= 5
    for formula in (
        "rank(-ret_5)",
        "change(mean(close, 20), 5) / std(ret_1, 60)",
        "where(volume_ratio < 1, sector_mean(ret_20) - ret_20, 0)",
        "highest(close, 50) - lowest(close, 50) + delay(ret_1, 3)",
    ):
        a, b = _language(p).run(formula), _language(q).run(formula)
        np.testing.assert_array_equal(a[:, :600], b[:, :600])
        assert np.isfinite(a[:40, 599]).any()


@pytest.mark.parametrize(
    "formula",
    [
        "delay(ret_5, -3)",
        "delay(ret_5, 0)",
        "delay(ret_5, 5 - 8)",
        "change(close, 999)",
        "close.T",
        "close[3]",
        "__import__('os')",
        "(lambda: 1)()",
        "[x for x in close]",
        "ret_5 ** 9",
        "tomorrow",
        "3",
        "rank(ret_5",
        "mean(ret_5, n=3)",
        'idea("x")',  # only expand() reads these; none may reach the runner
    ],
)
def test_what_the_language_refuses(formula: str) -> None:
    with pytest.raises(BadFormula):
        _language(panel(days=80)).run(formula)


def test_a_missing_value_is_not_a_failed_test() -> None:
    p = panel(days=80)
    says = _language(p).run("where(ret_20 < 5, 1, 2) * rank(ret_1)")
    assert np.isnan(says[:, 5]).all()  # ret_20 is unknown for the first 20 sessions


def test_an_idea_that_fails_one_exam_never_sees_the_next() -> None:
    p = panel()  # its days all fall after the learning years began, with no edge in them
    grades, verdict = judge(p, p.feature("ret_5"), 5, exam.outcomes(p, 5), sat_before=0)
    assert list(grades) == ["learn"] and verdict.startswith("buried")
