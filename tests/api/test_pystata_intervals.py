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
    state = SimpleNamespace(
        level=95, rows=rows, names=names.copy(), coefficients=rows["b"].copy()
    )
    matrix = SimpleNamespace(
        get=lambda name: {
            "e(b)": [state.coefficients],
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


@pytest.mark.parametrize("level", [99, None, 95])
def test_unavailable_intervals_preserve_inference(stata, level):
    stata.level = level
    if level == 95:
        del stata.rows["ll"]
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert df.loc["x", ["se", "t", "p"]].tolist() == [1.0, 2.0, 0.07]
    assert df[["ci95l", "ci95u", "ci90l", "ci90u"]].isna().all().all()


def test_stata_missing_bound(stata):
    stata.rows["ul"][0] = 9e307
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert np.isnan(df.loc["x", "ci95u"])
    assert df.loc["Intercept", "ci95u"] == 5.7


@pytest.mark.parametrize("case", ["names", "values", "eform", "absent", "width"])
def test_unmatched_table_keeps_only_estimates(stata, case):
    if case == "names":
        stata.names.reverse()
    elif case == "values":
        stata.rows["b"][0] = 100.0
    elif case == "eform":
        stata.rows["eform"] = [1, 0, 0]
    elif case == "width":
        for row in stata.rows.values():
            row.pop()
    else:
        stata.rows.clear()
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert df["b"].to_dict() == {"x": 2.0, "Intercept": 4.0}
    assert df[["se", "t", "p", "ci90l", "ci90u", "ci95l", "ci95u"]].isna().all().all()


def test_statistics_follow_row_names_and_stata_missing(stata):
    stata.rows["z"] = stata.rows.pop("t")
    stata.rows["se"][0] = 9e307
    del stata.rows["pvalue"]
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert np.isnan(df.loc["x", "se"])
    assert df.loc["Intercept", "se"] == 0.5
    assert df["t"].tolist() == [2.0, 8.0]
    assert df["p"].isna().all()


def test_no_table_does_not_invent_inference(stata, monkeypatch):
    matrix = sys.modules["sfi"].Matrix
    original = matrix.get

    def get(name):
        if name == "r(table)":
            raise ValueError("missing")
        if name == "e(V)":
            return np.eye(3)
        return original(name)

    monkeypatch.setattr(matrix, "get", get)
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert df["b"].tolist() == [2.0, 4.0]
    assert df[["se", "t", "p"]].isna().all().all()


def test_missing_coefficient_cannot_have_inference(stata):
    stata.coefficients[0] = stata.rows["b"][0] = 9e307
    df = StataResultWrapper.from_current(use_var_labels=False).coefficients
    assert df.loc["x"].isna().all()
    assert df.loc["Intercept", "se"] == 0.5
