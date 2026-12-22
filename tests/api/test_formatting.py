"""Snapshot tests for ETable coefficient formatting."""

import pytest
from helpers import OUTPUT_TYPES, render_table

import maketables as mt
from maketables.etable import _parse_coef_fmt
from maketables.extractors import get_extractor


class TestETableCoefFormat:
    """Snapshot tests for coef_fmt variations."""

    @pytest.mark.parametrize("output_type", OUTPUT_TYPES)
    @pytest.mark.parametrize(
        "coef_fmt",
        [
            pytest.param(None, id="default"),
            pytest.param("b:.3f \n [t:.2f]", id="with_tstat"),
            pytest.param("b:.3f \n (p:.4f)", id="with_pvalue"),
            pytest.param("b:.3f \n (se:.3f) \n [t:.2f]", id="all_stats"),
            pytest.param("b:.4f \n (se:.2f)", id="different_decimals"),
        ],
    )
    def test_coef_fmt(self, fitted_model, snapshot, coef_fmt, output_type):
        """Coefficient format variations."""
        kwargs = {} if coef_fmt is None else {"coef_fmt": coef_fmt}
        table = mt.ETable([fitted_model], **kwargs)
        assert render_table(table, output_type) == snapshot


@pytest.mark.parametrize("statsmodels_first", [False, True])
def test_coef_fmt_token_missing_from_one_model(
    fitted_model, statsmodels_ols, statsmodels_first
):
    """A token from any model's coef table renders; models lacking it show '-'."""
    models = [fitted_model, statsmodels_ols]
    if statsmodels_first:
        models.reverse()
    table = mt.ETable(models, coef_fmt="b:.3f [ci90l:.3f, ci90u:.3f]")
    coefs = table.df.loc["coef"]

    sm_col = 0 if statsmodels_first else 1
    sm_tidy = mt.extractors.get_extractor(statsmodels_ols).coef_table(statsmodels_ols)
    b, lo, hi = sm_tidy.loc["x", ["b", "ci90l", "ci90u"]]
    assert coefs.loc["x"].iloc[sm_col] == f"{b:.3f} [{lo:.3f}, {hi:.3f}]"

    pf_cell = coefs.loc["x"].iloc[1 - sm_col]
    pf_b = fitted_model.coef()["x"]
    assert pf_cell == f"{pf_b:.3f} [-, -]"


@pytest.mark.parametrize("statsmodels_first", [False, True])
def test_missing_token_has_no_stars(fitted_model, statsmodels_ols, statsmodels_first):
    """A significant coefficient cannot give a missing interval bound stars."""
    models = [fitted_model, statsmodels_ols]
    if statsmodels_first:
        models.reverse()
    table = mt.ETable(models, coef_fmt="b* [ci90l:.3f*]")
    row = table.df.loc["coef"].loc["x"]
    pf_cell, sm_cell = row.iloc[::-1] if statsmodels_first else row
    assert pf_cell.endswith("*** [-]")
    assert sm_cell.endswith("***]")


class TestCoefFmtParsing:
    """Tokens are whole words, and a format spec ends where it stops being valid."""

    CI_COLUMNS = frozenset({"ci95l", "ci95u"})

    @staticmethod
    def parse(coef_fmt, columns=frozenset()):
        return _parse_coef_fmt(coef_fmt, {}, set(columns))

    @pytest.mark.parametrize(
        ("coef_fmt", "title"),
        [
            pytest.param(
                "b (joint t:.2f)", "Coefficient (joint t-stats)", id="t-in-word"
            ),
            pytest.param("b (pages)", "Coefficient (pages)", id="p-starts-word"),
            pytest.param(
                "b (best se)", "Coefficient (best Std. Error)", id="se-in-word"
            ),
            pytest.param("b, t2", "Coefficient, t2", id="token-then-digit"),
        ],
    )
    def test_tokens_inside_words_are_literal(self, coef_fmt, title):
        """A token glued to letters, digits or '_' is plain text."""
        assert self.parse(coef_fmt)[1] == title

    @pytest.mark.parametrize(
        ("coef_fmt", "formats", "title"),
        [
            pytest.param(
                "{ci95l:.3f, ci95u:.3f}",
                [".3f", ".3f"],
                "{95% CI Lower, 95% CI Upper}",
                id="braces",
            ),
            pytest.param("<b:.2f>", [".2f"], "<Coefficient>", id="angle-brackets"),
            pytest.param(
                "b:.4f; se:.2f",
                [".4f", ".2f"],
                "Coefficient; Std. Error",
                id="semicolon",
            ),
        ],
    )
    def test_format_spec_stops_before_literal(self, coef_fmt, formats, title):
        """Text after a valid spec is kept as a literal, not folded into the spec."""
        elements, parsed_title = self.parse(coef_fmt, self.CI_COLUMNS)
        assert [e["format"] for e in elements if e["format"] is not None] == formats
        assert parsed_title == title

    @pytest.mark.parametrize(
        ("coef_fmt", "token", "spec", "stars"),
        [
            pytest.param("b:>8.2f", "b", ">8.2f", False, id="align"),
            pytest.param("b:,.0f", "b", ",.0f", False, id="thousands"),
            pytest.param("b:d", "b", "d", False, id="integer"),
            pytest.param("b:.3f*", "b", ".3f", True, id="stars"),
            pytest.param("t:*", "t", "", True, id="stars-no-spec"),
        ],
    )
    def test_valid_specs_unchanged(self, coef_fmt, token, spec, stars):
        """Specs that worked before parse exactly as before."""
        first = self.parse(coef_fmt)[0][0]
        assert (first["token"], first["format"], first["add_stars"]) == (
            token,
            spec,
            stars,
        )

    def test_escaped_newline_separates_tokens(self):
        r"""The two-character '\n' escape still separates tokens: 'b\nse'."""
        tokens = [e["token"] for e in self.parse("b\\nse")[0]]
        assert tokens == ["b", "\n", "se"]

    def test_rendered_braces_and_precision(self, fitted_model):
        """The closing brace and the requested precision both reach the table."""
        se = get_extractor(fitted_model).coef_table(fitted_model)["se"].iloc[0]
        html = mt.ETable([fitted_model], coef_fmt="b:.3f {se:.5f}").make("html")
        assert f"{{{se:.5f}}}" in html

    def test_rendered_word_keeps_letters(self, fitted_model):
        """Letters of a literal word stay letters in the cell, not statistics."""
        tstat = get_extractor(fitted_model).coef_table(fitted_model)["t"].iloc[0]
        html = mt.ETable([fitted_model], coef_fmt="b:.3f (joint t:.2f)").make("html")
        assert f"(joint {tstat:.2f})" in html


def test_missing_from_every_model(fitted_model):
    table = mt.ETable(fitted_model, coef_fmt="b:.3f [ci90l:.3f, ci90u] hr")
    expected = f"{fitted_model.coef()['x']:.3f} [-, -] -"
    assert table.df.loc["coef"].loc["x"].iloc[0] == expected
    assert expected in table.make("html")


def test_optional_token_can_be_custom(fitted_model):
    table = mt.ETable(
        fitted_model,
        coef_fmt=r"joint \[ci90l:.2f\]",
        custom_stats={"ci90l": [[1.25] * len(fitted_model.coef())]},
    )
    assert table.df.loc["coef"].loc["x"].iloc[0] == r"joint \[1.25\]"


def test_no_p_values_means_no_stars(monkeypatch, fitted_model):
    tidy = get_extractor(fitted_model).coef_table(fitted_model).drop(columns="p")
    monkeypatch.setattr(mt.ETable, "_extract_tidy_df", lambda _self, _model: tidy)
    table = mt.ETable(fitted_model, coef_fmt="b:.3f* (p)")
    assert table.df.loc["coef"].loc["x"].iloc[0] == f"{tidy.loc['x', 'b']:.3f} (-)"


def test_empty_signif_code_disables_stars(fitted_model):
    """signif_code=[] removes stars from cells and the significance note."""
    table = mt.ETable(fitted_model, signif_code=[])
    default = mt.ETable(fitted_model)

    b = fitted_model.coef()["x"]
    assert "*" in default.df.loc["coef"].loc["x"].iloc[0]
    assert table.df.loc["coef"].loc["x"].iloc[0].startswith(f"{b:.3f} \n")
    assert not any("*" in cell for cell in table.df.loc["coef"].to_numpy().ravel())
    assert "Significance levels" in default.notes
    assert "Significance levels" not in table.notes


@pytest.mark.parametrize("signif_code", [[0.05], [0.01, 0.05], (0.01, 0.05, 0.1)])
def test_signif_code_rejects_other_shapes(fitted_model, signif_code):
    with pytest.raises(ValueError, match="signif_code"):
        mt.ETable(fitted_model, signif_code=signif_code)
