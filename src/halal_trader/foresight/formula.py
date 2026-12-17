"""The language an idea is written in: a formula over what was known, and nothing else.

Claude writes ideas, code runs them, so the language decides what can go wrong. It
is Python's arithmetic over named fields and the functions below, read by a parser
that refuses everything else: no attributes, no imports, no loops. And **it cannot
look ahead**: every function reaches only backwards in time, so no formula can
hold tomorrow's price, however it is written.

    rank(-ret_5) * (news_burst < 0.5)
    sector_mean(ret_20) - ret_20
    rank(idea("quiet-ones")) * (volume_ratio < 1)

``idea("name")`` stands for an earlier idea. ``expand`` writes that idea's own formula
in its place before anything is run or stored, so what a formula means never depends
on what is later given the same name.
"""

from __future__ import annotations

import ast
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import numpy as np

from halal_trader.agent.panel import Floats
from halal_trader.foresight.exam import ranks

MAX_LENGTH: Final = 400  # as its author writes it
MAX_NODES: Final = 80
MAX_FULL_LENGTH: Final = 1500  # with the ideas it builds on written out
MAX_FULL_NODES: Final = 240
MAX_BACK: Final = 250

FUNCTIONS: Final[dict[str, str]] = {
    "rank(x)": "its place among the halal names that day, 0 (lowest) to 1 (highest)",
    "delay(x, n)": "x n sessions ago",
    "change(x, n)": "x now less x n sessions ago",
    "mean(x, n)": "average of the last n sessions",
    "std(x, n)": "standard deviation of the last n sessions",
    "highest(x, n)": "the largest of the last n sessions",
    "lowest(x, n)": "the smallest of the last n sessions",
    "sector_mean(x)": "the average of x over the halal names of its sector that day",
    "abs(x)": "",
    "log(x)": "natural logarithm; nothing for x <= 0",
    "sign(x)": "-1, 0 or 1",
    "where(test, a, b)": "a where the test holds, b elsewhere",
    "known(x)": "1 where x is known, 0 where it is missing",
}


class BadFormula(ValueError):
    """The formula cannot be run; the message says why, for its author."""


def _read(formula: str, length: int, nodes: int) -> ast.Expression:
    if len(formula) > length:
        raise BadFormula(f"a formula is at most {length} characters")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise BadFormula(f"not a formula: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > nodes:
        raise BadFormula("too long a formula: an idea this intricate fits the past, not a law")
    return tree


def readable(formula: str) -> bool:
    """False for what only describes itself in words, such as a trained model."""
    try:
        _read(formula, MAX_FULL_LENGTH, MAX_FULL_NODES)
    except BadFormula:
        return False
    return True


class _Earlier(ast.NodeTransformer):
    def __init__(self, formulas: Mapping[str, str]) -> None:
        self._formulas = formulas
        self.used: list[str] = []

    def visit_Call(self, node: ast.Call) -> ast.AST:
        match node:
            case ast.Call(
                func=ast.Name(id="idea"), args=[ast.Constant(value=str() as name)], keywords=[]
            ):
                if name not in self._formulas:
                    raise BadFormula(f"no earlier idea that runs is called {name!r}")
                if name not in self.used:
                    self.used.append(name)
                return _read(self._formulas[name], MAX_FULL_LENGTH, MAX_FULL_NODES).body
        return self.generic_visit(node)


def expand(formula: str, earlier: Mapping[str, str]) -> tuple[str, list[str]]:
    """(the formula with every ``idea("name")`` written out, the ideas it builds on)."""
    tree = _read(formula, MAX_LENGTH, MAX_NODES)
    writer = _Earlier(earlier)
    body = writer.visit(tree.body)
    if not writer.used:
        return formula, []
    full = ast.unparse(body)
    _read(full, MAX_FULL_LENGTH, MAX_FULL_NODES)
    return full, writer.used


def _windowed(x: Floats, n: int, how: Callable[..., Any]) -> Floats:
    out = np.full_like(x, np.nan)
    if x.shape[1] >= n:
        view = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)
        for i in range(x.shape[0]):
            out[i, n - 1 :] = how(view[i], axis=-1)
    return out


class Language:
    """``fields`` are stock x day arrays; ``allowed`` marks who is ranked each day."""

    def __init__(
        self, fields: Mapping[str, Floats], allowed: np.ndarray, sectors: Sequence[str]
    ) -> None:
        self._fields = fields
        self._allowed = allowed
        self._sectors = np.array(sectors)

    def run(self, formula: str) -> Floats:
        tree = _read(formula, MAX_FULL_LENGTH, MAX_FULL_NODES)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # windows with nothing in them
            value = self._value(tree.body)
        if not isinstance(value, np.ndarray):
            raise BadFormula("the formula is the same number for every stock")
        out = value.astype(np.float32)
        out[~np.isfinite(out)] = np.nan
        return out

    # ── reading the tree ──────────────────────────────────────────

    def _value(self, node: ast.expr) -> Any:
        match node:
            case ast.Constant(value=bool()):
                raise BadFormula("use numbers, not True or False")
            case ast.Constant(value=int() | float()):
                return float(node.value)  # type: ignore[arg-type]
            case ast.Name(id=name):
                if name not in self._fields:
                    raise BadFormula(f"unknown field {name!r}")
                return self._fields[name]
            case ast.UnaryOp(op=ast.USub(), operand=x):
                return -self._value(x)
            case ast.BinOp(left=a, op=op, right=b):
                return self._arithmetic(op, self._value(a), self._value(b))
            case ast.Compare(left=a, ops=[op], comparators=[b]):
                return self._compare(op, self._value(a), self._value(b))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
                return self._call(name, args)
        raise BadFormula(f"not allowed in a formula: {type(node).__name__}")

    @staticmethod
    def _arithmetic(op: ast.operator, a: Any, b: Any) -> Any:
        match op:
            case ast.Add():
                return a + b
            case ast.Sub():
                return a - b
            case ast.Mult():
                return a * b
            case ast.Div():
                return np.divide(a, b)
        raise BadFormula("only + - * / between values")

    @staticmethod
    def _compare(op: ast.cmpop, a: Any, b: Any) -> Any:
        if isinstance(op, ast.Gt | ast.GtE):
            held = a > b
        elif isinstance(op, ast.Lt | ast.LtE):
            held = a < b
        else:
            raise BadFormula("compare with < or >")
        # Unknown stays unknown: a missing value must not read as "the test failed".
        return np.where(np.isnan(a) | np.isnan(b), np.nan, held.astype(np.float32))

    def _call(self, name: str, args: list[ast.expr]) -> Any:
        wants = {f.split("(")[0]: f.count(",") + 1 for f in FUNCTIONS}
        if name not in wants:
            raise BadFormula(f"unknown function {name!r}")
        if len(args) != wants[name]:
            raise BadFormula(f"{name} takes {wants[name]} arguments")
        if name == "where":
            test, a, b = (self._value(x) for x in args)
            return np.where(np.isnan(test), np.nan, np.where(test != 0, a, b))
        x = self._value(args[0])
        if not isinstance(x, np.ndarray):
            raise BadFormula(f"{name} needs a field, not a number")
        if len(args) == 2:
            return self._back(name, x, self._sessions(args[1]))
        match name:
            case "abs":
                return np.abs(x)
            case "log":
                return np.log(np.where(x > 0, x, np.nan))
            case "sign":
                return np.sign(x)
            case "known":
                return np.isfinite(x).astype(np.float32)
            case "rank":
                return self._rank(x)
        return self._sector_mean(x)

    @staticmethod
    def _sessions(node: ast.expr) -> int:
        """A plain whole number: a window that varies, or reaches forward, cannot be written."""
        if not (isinstance(node, ast.Constant) and type(node.value) is int):
            raise BadFormula("the number of sessions is a whole number")
        if not 1 <= node.value <= MAX_BACK:
            raise BadFormula(f"look back 1 to {MAX_BACK} sessions")
        return node.value

    @staticmethod
    def _back(name: str, x: Floats, n: int) -> Any:
        if name in ("delay", "change"):
            before = np.full_like(x, np.nan)
            before[:, n:] = x[:, :-n]
            return before if name == "delay" else x - before
        hows: dict[str, Callable[..., Any]] = {
            "mean": np.mean,
            "std": np.std,
            "highest": np.max,
            "lowest": np.min,
        }
        return _windowed(x, n, hows[name])

    def _rank(self, x: Floats) -> Floats:
        out = np.full_like(x, np.nan, dtype=np.float32)
        usable = self._allowed & np.isfinite(x)
        for t in np.flatnonzero(usable.any(axis=0)):
            here = np.flatnonzero(usable[:, t])
            out[here, t] = ranks(x[here, t])
        return out

    def _sector_mean(self, x: Floats) -> Floats:
        out = np.full_like(x, np.nan, dtype=np.float32)
        seen = np.where(self._allowed, x, np.nan)
        for sector in np.unique(self._sectors):
            rows = self._sectors == sector
            out[rows] = np.nanmean(seen[rows], axis=0)
        return out
