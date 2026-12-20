"""Outcome comparisons in statsmodels multinomial logit tables."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import softmax

from maketables import ETable
from maketables.extractors import StatsmodelsExtractor


@pytest.fixture
def choices():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(300)
    y = np.digitize(x + rng.standard_normal(len(x)), [-0.5, 0.5])
    return pd.DataFrame({"x": x, "choice": np.array([1, 2, 10])[y]})


def test_binary_comparison_matches_logit(choices):
    data = choices.assign(y=(choices.choice > 1).astype(int))
    binary = smf.logit("y ~ x", data).fit(disp=False)
    multi = smf.mnlogit("y ~ x", data).fit(disp=False)
    extractor = StatsmodelsExtractor()
    pd.testing.assert_frame_equal(
        extractor.coef_table(multi).xs("1 vs 0"), extractor.coef_table(binary)
    )
    assert list(ETable(multi).df.columns) == [("y", "(1)", "1 vs 0")]


@pytest.mark.parametrize("formula", [True, False])
def test_comparisons_reconstruct_probabilities(choices, formula):
    if formula:
        fit = smf.mnlogit("choice ~ x", choices)
        terms = ["Intercept", "x"]
        labels = ["2 vs 1", "10 vs 1"]
    else:
        y = choices.choice.map({1: "bus", 2: "car", 10: "walk"})
        fit = sm.MNLogit(y.to_numpy(), sm.add_constant(choices.x.to_numpy()))
        terms = ["const", "x1"]
        labels = ["car vs bus", "walk vs bus"]
    result = fit.fit(disp=False)
    table = ETable(result, coef_fmt="b:.12f", head_order="")
    assert list(table.df.columns) == [("(1)", label) for label in labels]
    b = table.df.loc["coef"].loc[terms].to_numpy(dtype=float)
    logits = fit.exog @ b
    probs = softmax(np.column_stack([np.zeros(len(choices)), logits]), axis=1)
    np.testing.assert_allclose(probs, result.predict(), atol=1e-11, rtol=0)

    tidy = StatsmodelsExtractor().coef_table(result)
    for j, label in enumerate(labels):
        block = tidy.xs(label)
        se = np.asarray(result.bse)[:, j]
        np.testing.assert_allclose(block["se"], se)
        np.testing.assert_allclose(block["t"], np.asarray(result.tvalues)[:, j])
        np.testing.assert_allclose(block["p"], np.asarray(result.pvalues)[:, j])
        for level, z in [(90, 1.644853627), (95, 1.959963985)]:
            np.testing.assert_allclose(
                block[f"ci{level}l"], b[:, j] - z * se, atol=1e-9
            )
            np.testing.assert_allclose(
                block[f"ci{level}u"], b[:, j] + z * se, atol=1e-9
            )


def test_mixed_models_keep_model_metadata(choices):
    multi = smf.mnlogit("choice ~ x", choices).fit(disp=False)
    ols = smf.ols("choice ~ x", choices.iloc[:100]).fit()
    table = ETable(
        [multi, ols],
        model_heads=["A", "B"],
        head_order="h",
        keep="x",
        labels={"x": "Cost"},
        custom_model_stats={"Sample": ["Full", "Subset"]},
    )
    assert list(table.df.columns) == [
        ("A", "(1)", "2 vs 1"),
        ("A", "(1)", "10 vs 1"),
        ("B", "(2)", ""),
    ]
    assert list(table.df.loc["coef"].index) == ["Cost"]
    assert table.df.loc["stats", "Sample"].tolist() == ["Full", "", "Subset"]
    assert table.df.loc["stats", "Observations"].tolist() == ["300", "", "100"]
    assert "10 vs 1" in table.make(type="tex")
