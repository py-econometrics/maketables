"""Exercise the SFI boundary without a Stata installation."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

import maketables as mt
from maketables import extractors, pystata_extractor
from maketables.pystata_extractor import PyStataExtractor, StataResultWrapper


@pytest.fixture
def stata(monkeypatch):
    names = ["x", "1b.group", "_cons"]
    rows = {
        "b": [2.0, 0.0, 4.0],
        "se": [1.0, 0.0, 0.5],
        "t": [2.0, 0.0, 8.0],
        "pvalue": [0.07, 1.0, 0.001],
        "df": [10.0, 10.0, 10.0],
        "ll": [-0.3, 0.0, 2.5],
        "ul": [4.1, 0.0, 5.7],
    }
    state = SimpleNamespace(level=95, rows=rows, names=names.copy())
    matrix = SimpleNamespace(
        get=lambda name: {
            "e(b)": [[2.0, 0.0, 4.0]],
            "r(table)": list(state.rows.values()),
        }[name],
        getColNames=lambda name: names if name == "e(b)" else state.names,
        getRowNames=lambda name: list(state.rows) if name == "r(table)" else [],
    )
    sfi = SimpleNamespace(
        Matrix=matrix,
        Scalar=SimpleNamespace(getValue=lambda name: {"r(level)": state.level}[name]),
        Missing=SimpleNamespace(isMissing=lambda x: x >= 8.99e307),
    )
    monkeypatch.setitem(sys.modules, "sfi", sfi)
    monkeypatch.setattr(pystata_extractor, "PYSTATA_AVAILABLE", True)
    monkeypatch.setattr(extractors, "_EXTRACTOR_REGISTRY", [PyStataExtractor()])
    return state


@pytest.mark.parametrize(("level", "other"), [(90, 95), (95, 90)])
def test_reported_bounds_follow_coefficients(stata, level, other):
    stata.level = level
    model = StataResultWrapper.from_current(use_var_labels=False)
    df = model.coefficients
    assert list(df.index) == ["x", "Intercept"]
    np.testing.assert_array_equal(
        df[[f"ci{level}l", f"ci{level}u"]], [[-0.3, 4.1], [2.5, 5.7]]
    )
    fmt = f"b:.3f [ci{level}l:.3f, ci{level}u:.3f] [ci{other}l, ci{other}u]"
    table = mt.ETable(model, coef_fmt=fmt, model_stats=["N"])
    assert "x & 2.000 [-0.300, 4.100] [-, -]" in table.make("tex")


@pytest.mark.parametrize(
    "case", ["names", "values", "level", "missing", "rows", "eform"]
)
def test_unverified_intervals_are_missing(stata, case):
    if case == "names":
        stata.names.reverse()
    elif case == "values":
        stata.rows["b"][0] = 100.0
    elif case == "level":
        stata.level = 99
    elif case == "missing":
        stata.level = None
    elif case == "rows":
        del stata.rows["ll"]
    else:
        stata.rows["eform"] = [1, 0, 0]
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert df.loc["x", "b"] == 2.0
    assert df[["ci95l", "ci95u", "ci90l", "ci90u"]].isna().all().all()


def test_stata_missing_bound(stata):
    stata.rows["ul"][0] = 9e307
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert np.isnan(df.loc["x", "ci95u"])
    assert df.loc["Intercept", "ci95u"] == 5.7
