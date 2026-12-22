"""Snapshot tests for table statistics."""

import numpy as np
import pandas as pd
import pytest
from helpers import OUTPUT_TYPES, render_table

import maketables as mt
from maketables.dtable import _is_dummy_series


class TestETableModelStats:
    """Snapshot tests for model_stats variations."""

    @pytest.mark.parametrize("output_type", OUTPUT_TYPES)
    @pytest.mark.parametrize(
        ("model_stats", "model_stats_labels"),
        [
            pytest.param(["N", "r2", "adj_r2", "rmse"], None, id="extended"),
            pytest.param(["N"], None, id="minimal"),
            pytest.param(["N", "r2", "se_type"], None, id="with_se_type"),
            pytest.param(
                ["N", "r2"],
                {"N": "Sample Size", "r2": "R-squared"},
                id="custom_labels",
            ),
            pytest.param(["N", "aic", "bic"], None, id="aic_bic"),
        ],
    )
    def test_model_stats(
        self,
        fitted_model,
        snapshot,
        model_stats,
        model_stats_labels,
        output_type,
    ):
        """Model statistics variations."""
        table = mt.ETable(
            [fitted_model],
            model_stats=model_stats,
            model_stats_labels=model_stats_labels,
        )
        assert render_table(table, output_type) == snapshot

    @pytest.mark.parametrize(
        ("stats_order", "expected_rows"),
        [
            (None, ["Average", "Observations", "R²"]),
            ("cs", ["Average", "Observations", "R²"]),
            ("sc", ["Observations", "R²", "Average"]),
            ("c", ["Average"]),
            ("s", ["Observations", "R²"]),
            ("", []),
        ],
    )
    def test_stats_order(self, fitted_model, stats_order, expected_rows):
        """Order or hide built-in and custom model-statistic blocks."""
        table = mt.ETable(
            [fitted_model],
            model_stats=["N", "r2"],
            custom_model_stats={"Average": [1.23]},
            stats_order=stats_order,
        )

        if "stats" not in table.df.index.get_level_values(0):
            actual_rows = []
        else:
            actual_rows = table.df.xs("stats").index.tolist()
        assert actual_rows == expected_rows

    @pytest.mark.parametrize("values", [["Yes"], ["Yes", "No", "Yes"]])
    def test_custom_model_stats_needs_one_entry_per_model(self, fitted_models, values):
        """A custom_model_stats row must align with the models."""
        with pytest.raises(ValueError, match="one entry per model"):
            mt.ETable(fitted_models, custom_model_stats={"Controls": values})

    @pytest.mark.parametrize(
        "values",
        ["ab", {"a": 1, "b": 2}, {1, 2}, [[1], [2]], np.array([[1], [2]]), np.array(1)],
    )
    def test_custom_model_stats_reject_invalid_rows(self, fitted_models, values):
        with pytest.raises(TypeError, match="custom_model_stats"):
            mt.ETable(fitted_models, custom_model_stats={"Controls": values})

    @pytest.mark.parametrize("stats_order", ["cs", "sc"])
    @pytest.mark.parametrize("index", [[1, 0], ["A", "B"]])
    def test_custom_rows_follow_model_order(self, simple_df, stats_order, index):
        import statsmodels.formula.api as smf

        models = [smf.ols("y ~ x", simple_df.iloc[:n]).fit() for n in (5, 8)]
        controls = pd.Series(["Yes", "No"], index=index)
        table = mt.ETable(
            models,
            model_stats=["N"],
            custom_model_stats={"Controls": controls},
            stats_order=stats_order,
        )
        stats = table.df.loc["stats"]
        assert stats.loc["Observations"].tolist() == ["5", "8"]
        assert stats.loc["Controls"].tolist() == ["Yes", "No"]
        assert list(stats.index) == (
            ["Controls", "Observations"]
            if stats_order == "cs"
            else ["Observations", "Controls"]
        )

    @pytest.mark.parametrize("row", [list, tuple, np.array, pd.Series])
    def test_custom_rows_allow_explicit_missing_values(self, fitted_models, row):
        values = {"Controls": row(["Yes", None])}
        original = values["Controls"]
        table = mt.ETable(fitted_models, custom_model_stats=values)
        assert values["Controls"] is original
        assert "Controls & Yes &  " in table.make("tex")

    def test_stats_order_rejects_invalid_value(self, fitted_model):
        """Reject unsupported model-statistic block orders."""
        with pytest.raises(ValueError, match="stats_order"):
            mt.ETable([fitted_model], stats_order="invalid")

    def test_model_stats_string_is_one_key(self, fitted_model):
        """A plain string is one stat key, not a sequence of characters."""
        as_str = mt.ETable([fitted_model], model_stats="r2")
        as_list = mt.ETable([fitted_model], model_stats=["r2"])
        assert as_str.df.xs("stats").index.tolist() == ["R²"]
        assert as_str.df.equals(as_list.df)

    def test_model_stats_duplicate_display_labels_raise(self, fitted_model):
        """Two stats shown under one label would silently drop a row."""
        with pytest.raises(ValueError, match="same label 'R2'"):
            mt.ETable(
                [fitted_model],
                model_stats=["r2", "adj_r2"],
                model_stats_labels={"r2": "R2", "adj_r2": "R2"},
            )

    def test_model_stats_unknown_key_shows_dash(self, fitted_model):
        """Unknown keys stay as a row of "-" (models may lack a statistic)."""
        table = mt.ETable([fitted_model], model_stats=["N", "not_a_stat"])
        stats = table.df.xs("stats")
        assert stats.index.tolist() == ["Observations", "not_a_stat"]
        assert stats.loc["not_a_stat"].tolist() == ["-"]


class TestBTableStats:
    """Snapshot tests for BTable statistics."""

    def test_accepts_list_group_for_column_combinations(
        self,
        btable_factorial_df,
        snapshot,
    ):
        """Accept list-valued groups for column combinations."""
        pytest.importorskip("pyfixest")
        table = mt.BTable(
            btable_factorial_df,
            vars=["x", "z"],
            group=["treatment", "period"],
            stats=["mean"],
        )

        assert table.df.to_csv().strip() == snapshot

    def test_byrow_splits_table_into_row_groups_with_independent_pvalues(
        self,
        btable_factorial_df,
        snapshot,
    ):
        """Byrow row-groups the table and tests balance separately within each group."""
        pytest.importorskip("pyfixest")
        df = btable_factorial_df.copy()
        # Alternate role within each treatment block (not aligned with it),
        # so both roles see both treatment levels and the p-value regression
        # has variation to estimate within every row-group.
        df["role"] = ["A", "B"] * 8
        table = mt.BTable(
            df,
            vars=["x", "z"],
            group="treatment",
            byrow="role",
            stats=["mean"],
        )

        assert table.df.to_csv().strip() == snapshot


def test_dtable_mean_std_suppresses_std_for_binary_variables(
    dtable_binary_df,
    snapshot,
):
    table = mt.DTable(
        dtable_binary_df,
        vars=["binary", "continuous"],
        stats=["mean_std"],
    )

    assert table.df.to_csv().strip() == snapshot


def test_dtable_mean_newline_std_suppresses_std_for_grouped_binary_variables(
    dtable_binary_df,
    snapshot,
):
    table = mt.DTable(
        dtable_binary_df,
        vars=["binary", "continuous"],
        stats=["mean_newline_std"],
        bycol=["group"],
    )

    assert table.df.to_csv().strip() == snapshot


def test_btable_mean_std_suppresses_std_for_binary_variables(
    dtable_binary_df,
    snapshot,
):
    pytest.importorskip("pyfixest")
    table = mt.BTable(
        dtable_binary_df,
        vars=["binary", "continuous"],
        group="group",
        stats=["mean_std"],
    )

    assert table.df.to_csv().strip() == snapshot


def test_is_dummy_series_detects_two_unique_nonmissing_values(
    binary_type_df,
    snapshot,
):
    results = {
        col: _is_dummy_series(binary_type_df[col]) for col in binary_type_df.columns
    }

    assert results == snapshot
