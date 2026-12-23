"""Balance tables: descriptive stats by group with per-variable p-values."""

from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from .dtable import DTable, _end_sentence

PyfixestVcov = Literal["iid", "hetero", "HC1", "HC2", "HC3", "nid"]

# Optional imports
try:
    import pyfixest as pf

    HAS_PYFIXEST = True
except ImportError:
    HAS_PYFIXEST = False


class BTable(DTable):
    """
    Balancing table: descriptive stats by group + per-variable p-values.

    Inherits DTable to build the stats table, then adds a 'p-value' column:
    For each variable, BTable fits a pyfixest regression on group indicators.
    It reports the indicator's t-test p-value for two groups and a joint
    chi-square Wald test for more groups. Fixed effects adjust the tests
    only. The displayed group summaries use the original observations.
    You can add fixed_effects and specify the `vcov` option, for instance
    to implement clustering (see pyfixest documentation).

    Parameters
    ----------
    df : pd.DataFrame
        Source data.
    vars : list[str]
        Variables to include.
    group : str | list[str]
        Grouping column(s) in df.
    byrow : str, optional
        Optional row-grouping column (e.g. splits the table into a block of
        rows per byrow level, such as "Principal" vs "Agent"). When set, the
        group-effects regression used for the p-value column is run
        separately within each byrow level, so the p-value tests balance
        across `group` *within* that row-group rather than pooling across
        byrow levels. Default None (no row grouping, matching prior behavior).
    labels : dict, optional
        Variable labels (used for display and in notes).
    digits : int, optional
        Rounding for stats in the DTable. Default 2.
    pdigits : int, optional
        Rounding for p-values. Default 3.
    vcov : str | dict, optional
        VCV for the p-value models ("iid", "hetero", "HC1", "HC2", "HC3" or
        {"CRV1": "cluster"}). Default "iid".
    fixed_effects : list[str] | None
        Optional fixed effects absorbed in the p-value regressions and listed
        in the notes. Default None.
    stats : list[str] | None
        Stats for DTable (default ["mean", "std"]).
    stats_labels : dict[str, str] | None
        Custom labels for stats (used in header/notes).
    hide_stats : bool
        Hide stats names in the header (list them in notes instead). Default False.
    counts_row_below : bool
        If True and balanced N, show a single counts row at bottom. Default False.
    observed : bool
        Only consider observed categories when grouping. Default False.
    notes : str | None, optional
        Omit notes or pass "" to generate notes from the table settings.
        Pass None to suppress notes or a nonempty string for a custom note.
    kwargs : dict
        Passed through to DTable/MTable (e.g., caption, tab_label, rgroup_display).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        vars: list[str],
        group: str | list[str],
        *,
        byrow: str | None = None,
        labels: dict[str, str] | None = None,
        digits: int = 2,
        pdigits: int = 3,
        vcov: str | dict[str, str] = "iid",
        fixed_effects: list[str] | None = None,
        stats: list[str] | None = None,
        stats_labels: dict[str, str] | None = None,
        format_spec: dict[str | tuple, str] | None = None,
        hide_stats: bool = False,
        counts_row_below: bool = False,
        observed: bool = False,
        notes: str | None = "",
        **kwargs: Any,
    ) -> None:
        if not HAS_PYFIXEST:
            raise ImportError(
                "BTable requires pyfixest. Install it with:\n"
                "  pip install pyfixest\n"
                "or\n"
                "  pip install maketables[pystata]"
            )

        group_cols = [group] if isinstance(group, str) else list(group)
        if not group_cols:
            raise ValueError("group must contain at least one column.")
        if not all(col in df.columns for col in group_cols):
            raise ValueError(
                "group must be a column or list of columns in the DataFrame."
            )
        if byrow is not None and byrow not in df.columns:
            raise ValueError("byrow must be a column in the DataFrame.")
        for v in vars:
            if v not in df.columns:
                raise ValueError(f"Variable '{v}' not in DataFrame.")

        stats = ["mean", "std"] if stats is None else list(stats)

        # Build the descriptive stats table via DTable
        super().__init__(
            df=df,
            vars=vars,
            stats=stats,
            bycol=group_cols,
            byrow=byrow,
            labels=labels,
            stats_labels=stats_labels,
            format_spec=format_spec,
            digits=digits,
            notes="",
            counts_row_below=counts_row_below,
            hide_stats=hide_stats,
            observed=observed,
            **kwargs,
        )

        # Compute p-values per variable from a group-effects regression
        pvalue_df = df
        pvalue_group = group_cols[0]
        if len(group_cols) > 1:
            pvalue_df = df.copy()
            pvalue_group = "maketables_btable_group"
            while pvalue_group in pvalue_df.columns:
                pvalue_group = f"{pvalue_group}_"

            group_values = pvalue_df[group_cols].astype("string")
            interaction = group_values.fillna("").agg(" | ".join, axis=1)
            interaction[group_values.isna().any(axis=1)] = pd.NA
            pvalue_df[pvalue_group] = interaction

        # pyfixest 0.70 rejects object-dtype fixed effects; pass them as strings.
        object_fes = [fe for fe in fixed_effects or [] if pvalue_df[fe].dtype == object]
        if object_fes:
            if pvalue_df is df:
                pvalue_df = df.copy()
            pvalue_df[object_fes] = pvalue_df[object_fes].astype("string")

        pvals = pd.Series(index=self.df.index, dtype=str)

        fe_suffix = ""
        if fixed_effects:
            fe_suffix = f" | {' + '.join(fixed_effects)}"

        # With byrow set, self.df has one block of `vars` rows per byrow
        # level (in the order DTable actually laid them out), and the
        # group-effects test must run separately within each block so the
        # p-value reflects balance across `group` *within* that row-group.
        # Without byrow, this is a single implicit block over the full data,
        # identical to the pre-byrow behavior.
        if byrow is None:
            row_blocks = [(None, pvalue_df)]
        else:
            byrow_levels = pd.unique(self.df.index.get_level_values(0))
            row_blocks = [
                (level, pvalue_df[pvalue_df[byrow] == level]) for level in byrow_levels
            ]

        row_pos = 0
        for _, block_df in row_blocks:
            n_groups = block_df[pvalue_group].nunique()
            if n_groups < 2:
                # Nothing to test: this row-group never sees more than one
                # `group` value, so there's no balance to check.
                pvals.iloc[row_pos : row_pos + len(vars)] = ""
                row_pos += len(vars)
                continue

            for var in vars:
                formula = f"{var} ~ i({pvalue_group}){fe_suffix}"
                feols_vcov = cast("PyfixestVcov | dict[str, str]", vcov)
                model: Any = pf.feols(formula, data=block_df, vcov=feols_vcov)

                # Only group indicators and an optional intercept enter this
                # regression. Indicator names vary across pyfixest versions.
                names = model.coef().index
                group_idx = np.flatnonzero(names != "Intercept")
                if len(group_idx) == 1:
                    pval = float(model.pvalue().iloc[group_idx[0]])
                else:
                    R = np.eye(len(names))[group_idx]
                    q = np.zeros(len(group_idx))
                    pval = float(model.wald_test(R, q, distribution="chi2").pvalue)

                pvals.iloc[row_pos] = f"{pval:.{pdigits}f}"
                row_pos += 1

        # Append the p-value column; handle MultiIndex columns
        if isinstance(self.df.columns, pd.MultiIndex):
            new_key = tuple([""] * (self.df.columns.nlevels - 1) + ["p-value"])
            self.df[new_key] = pvals
        else:
            self.df["p-value"] = pvals

        # Build default notes if not provided
        if notes == "":
            # Stats dictionary (for notes when hidden)
            sdict = {
                "count": "N",
                "mean": "Mean",
                "std": "Std. Dev.",
                "mean_std": "Mean (Std. Dev.)",
                "mean_newline_std": "Mean (Std. Dev.)",
                "min": "Min",
                "max": "Max",
                "var": "Variance",
                "median": "Median",
            }
            if stats_labels is not None:
                sdict.update(stats_labels)

            chunks = []
            if hide_stats:
                slist = [sdict.get(k, k) for k in stats]
                if counts_row_below:
                    slist = [s for s in slist if s.lower() != "n"]
                chunks.append(
                    _end_sentence("Displayed statistics are " + ", ".join(slist))
                )

            se_str = ""
            if isinstance(vcov, str) and vcov in {"hetero", "HC1", "HC2", "HC3"}:
                se_str = "robust standard errors"
            elif isinstance(vcov, dict):
                clusters = []
                for k, v in vcov.items():
                    if k in {"CRV1", "CRV3"}:
                        clusters.append((labels or {}).get(v, v))
                if clusters:
                    se_str = "standard errors clustered on " + ", ".join(clusters)

            fe_str = ""
            if fixed_effects:
                fe_str = ", ".join((labels or {}).get(fx, fx) for fx in fixed_effects)

            if fe_str and se_str:
                chunks.append(
                    _end_sentence(
                        f"p-values based on specifications including {fe_str} "
                        f"fixed effects and {se_str}"
                    )
                )
            elif fe_str:
                chunks.append(
                    f"p-values based on specifications including {fe_str} "
                    "fixed effects."
                )
            elif se_str:
                chunks.append(_end_sentence(f"p-values based on {se_str}"))

            if chunks:
                self.notes = "Note: " + " ".join(chunks)
        else:
            self.notes = notes
