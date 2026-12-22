"""Layered tests for the tex/typst/docx/PDF output formats.

Each format is tested at the most stable layer available instead of diffing
compiled artifacts byte-for-byte:
- typst/tex: snapshot the generated source directly.
- docx: snapshot a python-docx extraction (cell and paragraph text), not the
  .docx file.
- PDF: a compile smoke test (pass/fail) plus a pdfplumber text-content
  snapshot, skipped when the required CLI (pdflatex/typst) isn't on PATH -
  these are dev-only checks, not something CI is required to provide.
- Text round trip: strings with markup characters in the caption, notes,
  coefficient labels and model heads must appear unchanged in the PDF.

All layers run against the ``sample_table`` fixture family from conftest.py
(ETable, DTable and BTable variants), so each renderer sees plain, multi-model,
formatted, merged-header and wide tables.
"""

import re
import shutil
import subprocess

import pandas as pd
import pytest
from helpers import normalize_latex, normalize_typst

import maketables as mt

HAS_PDFLATEX = shutil.which("pdflatex") is not None
HAS_TYPST = shutil.which("typst") is not None

needs_pdflatex = pytest.mark.skipif(
    not HAS_PDFLATEX, reason="pdflatex not found on PATH"
)
needs_typst = pytest.mark.skipif(not HAS_TYPST, reason="typst CLI not found on PATH")

TEX_PREAMBLE = (
    "\\documentclass{article}\n"
    "\\usepackage{booktabs}\n"
    "\\usepackage{makecell}\n"
    "\\usepackage{tabularx}\n"
    "\\usepackage{threeparttable}\n"
    "\\usepackage[margin=1in]{geometry}\n"
    "\\usepackage{amssymb}\n"
    "\\pagestyle{empty}\n"
    "\\begin{document}\n"
)
TEX_POSTAMBLE = "\n\\end{document}\n"

CI_COEF_FMT = "b:.3f (se:.3f) [ci95l:.3f, ci95u:.3f]"


def latex_notes(tex: str) -> str:
    """Return the notes text inside the threeparttable notes minipage."""
    match = re.search(r"\\footnotesize\n(.*)\\end\{minipage\}", tex, re.DOTALL)
    assert match is not None, tex
    return match.group(1)


def docx_table_text(document) -> list[list[list[str]]]:
    """Extract each table's cell text, ignoring run-level styling."""
    return [
        [[cell.text for cell in row.cells] for row in table.rows]
        for table in document.tables
    ]


def docx_paragraph_text(document) -> list[str]:
    """Extract non-empty body paragraphs (caption, notes), ignoring styling."""
    return [p.text for p in document.paragraphs if p.text.strip()]


def pdf_text(pdf_path, *, x_tolerance_ratio=None) -> str:
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join(
            page.extract_text(x_tolerance_ratio=x_tolerance_ratio) or ""
            for page in pdf.pages
        )


def compile_typst(table, tmp_path, *, check):
    """Write the table's typst source to tmp_path and compile it to out.pdf."""
    typ_path = tmp_path / "out.typ"
    typ_path.write_text(table.make(type="typst"), encoding="utf-8")
    return subprocess.run(
        ["typst", "compile", typ_path.name, "out.pdf"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=check,
    )


def compile_pdflatex(table, tmp_path, *, check):
    """Wrap the table's tex source in a document and compile it to out.pdf."""
    tex_path = tmp_path / "out.tex"
    tex_path.write_text(
        TEX_PREAMBLE + table.make(type="tex") + TEX_POSTAMBLE, encoding="utf-8"
    )
    return subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=check,
    )


class TestTypstOutput:
    """Layer 2/4 tests for the typst renderer."""

    def test_typst_snapshot(self, sample_table, snapshot):
        """Snapshot the generated typst source."""
        assert normalize_typst(sample_table.make(type="typst")) == snapshot

    @needs_typst
    def test_typst_compiles(self, sample_table, tmp_path):
        """Compile smoke test: the typst CLI accepts the generated source."""
        result = compile_typst(sample_table, tmp_path, check=False)
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "out.pdf").stat().st_size > 0

    @needs_typst
    def test_typst_pdf_content(self, sample_table, tmp_path, snapshot):
        """Snapshot the text extracted from the compiled typst PDF."""
        compile_typst(sample_table, tmp_path, check=True)
        assert pdf_text(tmp_path / "out.pdf") == snapshot


class TestLatexOutput:
    """Layer 2/4 tests for the LaTeX renderer."""

    def test_tex_snapshot(self, sample_table, snapshot):
        """Snapshot the generated LaTeX source."""
        assert normalize_latex(sample_table.make(type="tex")) == snapshot

    @needs_pdflatex
    def test_latex_compiles(self, sample_table, tmp_path):
        """Compile smoke test: pdflatex accepts the generated tex source."""
        result = compile_pdflatex(sample_table, tmp_path, check=False)
        assert result.returncode == 0, result.stdout[-2000:]
        assert (tmp_path / "out.pdf").stat().st_size > 0

    def test_ci_note_percent_escaped(self, fitted_model):
        """The default note's "95% CI" labels must not start a TeX comment."""
        table = mt.ETable([fitted_model], coef_fmt=CI_COEF_FMT)
        notes_tex = latex_notes(table.make(type="tex"))
        assert r"[95\% CI Lower, 95\% CI Upper]" in notes_tex
        assert re.search(r"(?<!\\)%", notes_tex) is None
        # Escaping happens at TeX emission; other formats keep the plain label.
        assert "95% CI Lower" in table.notes

    @pytest.mark.parametrize(
        ("notes", "expected"),
        [
            ("50% share", r"50\% share"),
            (r"already escaped 10\%", r"already escaped 10\%"),
            ("line one\n%line two", r"line one\\\%line two"),
        ],
    )
    def test_notes_percent_escaped(self, notes, expected):
        table = mt.MTable(pd.DataFrame({"a": [1]}), notes=notes)
        assert latex_notes(table.make(type="tex")) == expected

    @needs_pdflatex
    def test_ci_note_compiles(self, fitted_model, tmp_path):
        table = mt.ETable([fitted_model], coef_fmt=CI_COEF_FMT)
        result = compile_pdflatex(table, tmp_path, check=False)
        assert result.returncode == 0, result.stdout[-2000:]

    # A line starting with "[" after a line break: LaTeX reads "\\ [...]" as
    # the optional spacing argument of \\ (it skips spaces to find "[").
    BRACKET_AFTER_BREAK = re.compile(r"\\\\\s*\[")

    @pytest.mark.parametrize(
        "coef_fmt",
        ["b:.3f \n [t:.2f]", "b:.3f\n[t:.2f]", "b:.3f \n (se:.3f) \n [t:.2f]"],
    )
    def test_coef_fmt_bracket_line(self, fitted_model, coef_fmt):
        """A coef_fmt line starting with '[' is not emitted as \\[...]."""
        tex = mt.ETable([fitted_model], coef_fmt=coef_fmt).make(type="tex")
        assert "\\makecell" in tex
        assert not self.BRACKET_AFTER_BREAK.search(tex)
        # No space after {}: it would be typeset and push the line off-centre.
        assert "\\\\{}[" in tex

    @pytest.mark.parametrize(
        "where", ["cell", "row label", "column label", "row group", "notes"]
    )
    def test_bracket_line_in_mtable(self, where):
        """Every place a newline becomes \\ guards a following '['."""
        cell = "1.0\n[2.0]" if where == "cell" else "1.0"
        row = "x\n[y]" if where == "row label" else "x"
        col = "a\n[b]" if where == "column label" else "a"
        group = "g\n[h]" if where == "row group" else "g"
        notes = "95% CI\n[second]" if where == "notes" else ""
        index = pd.MultiIndex.from_tuples([(group, row)])
        table = mt.MTable(
            pd.DataFrame({col: [cell]}, index=index), notes=notes, rgroup_display=True
        )
        tex = table.make(type="tex", tex_style={"group_header_format": "%s"})
        bracketed = {
            "cell": "[2.0]",
            "row label": "[y]",
            "column label": "[b]",
            "row group": "[h]",
            "notes": r"95\% CI\\{}[second]",
        }
        assert bracketed[where] in tex
        assert not self.BRACKET_AFTER_BREAK.search(tex)

    @needs_pdflatex
    def test_coef_fmt_bracket_line_compiles(self, fitted_model, tmp_path):
        """The bracketed second line typesets instead of failing to compile."""
        table = mt.ETable([fitted_model], coef_fmt="b:.3f \n [t:.2f]")
        result = compile_pdflatex(table, tmp_path, check=False)
        assert result.returncode == 0, result.stdout[-2000:]
        tstat = f"[{fitted_model.tstat().iloc[0]:.2f}]"
        assert tstat in pdf_text(tmp_path / "out.pdf")


class TestLatexPdfOutput:
    """Layer 4 PDF-content snapshot for the LaTeX renderer (needs pdflatex)."""

    @needs_pdflatex
    def test_pdf_content(self, fitted_model, tmp_path, snapshot):
        """Snapshot the text extracted from the compiled LaTeX PDF."""
        compile_pdflatex(mt.ETable([fitted_model]), tmp_path, check=True)
        assert pdf_text(tmp_path / "out.pdf") == snapshot


class TestDocxOutput:
    """Layer 3 tests for the docx renderer."""

    def test_docx_content(self, sample_table, tmp_path, snapshot):
        """Snapshot a python-docx extraction of table cells and caption/notes."""
        docx_path = tmp_path / "out.docx"
        sample_table.save(type="docx", file_name=str(docx_path), replace=True)

        import docx

        document = docx.Document(str(docx_path))
        assert {
            "tables": docx_table_text(document),
            "paragraphs": docx_paragraph_text(document),
        } == snapshot


# Text placed in a table must appear unchanged in the compiled PDF. Each case
# puts one string with a markup character into one part of the table, so a
# compile error and silently changed text both fail.

# Each string has a word found nowhere else in the table, so a match can only
# come from the part under test.
STRINGS = {
    "percent": "pct 50% share",
    "ampersand": "amp R&D",
    "underscore": "und log_wage",
    "hash": "hsh No. #3",
    "dollar": "dol $5 bill",
    "brace": "brc set {a}",
    "caret": "crt x^2 term",
    "tilde": "tld approx ~ 1",
    "less_than": "lth p < 0.07",
    "at": "ats user@example",
    "star": "str a * b",
    "bracket": "brk [0, 1] range",
    "line_comment": "day // night",
    "block_comment": "age /* years */ total",
}

PARTS = ["caption", "notes", "coef_label", "model_head"]


class _Result:
    """Minimal plug-in result with one coefficient, x."""

    @property
    def __maketables_coef_table__(self):
        return pd.DataFrame({"b": [0.5], "se": [0.1], "p": [0.01]}, index=["x"])

    def __maketables_stat__(self, key):
        return {"N": 100}.get(key)

    @property
    def __maketables_depvar__(self):
        return "y"


def _table(part, text):
    kwargs = {
        "caption": {"caption": text, "notes": "Plain note."},
        "notes": {"notes": text},
        "coef_label": {"labels": {"x": text}, "notes": "Plain note."},
        "model_head": {"model_heads": [text], "notes": "Plain note."},
    }[part]
    return mt.ETable([_Result()], model_stats=["N"], **kwargs)


def _normalize_whitespace(text):
    return " ".join(text.split())


def test_whitespace_preserves_word_boundaries():
    expected = "Support rose by 50% after treatment."
    assert _normalize_whitespace("Support  rose by 50%\nafter treatment.") == expected
    assert _normalize_whitespace("Supportrose by 50% after treatment.") != expected


def _assert_pdf_text(path, text):
    # The default 3-point gap misses spaces in small LaTeX notes.
    actual = pdf_text(path, x_tolerance_ratio=0.25)
    assert _normalize_whitespace(text) in _normalize_whitespace(actual)


LATEX_UNESCAPED = {
    "percent",
    "ampersand",
    "underscore",
    "hash",
    "dollar",
    "brace",
    "caret",
    "tilde",
    "less_than",
}
TYPST_UNESCAPED = {"dollar", "tilde", "at", "line_comment"}


def _known_failure(fmt, part, key):
    """Return why a case fails today, or None if it should pass."""
    if fmt == "latex":
        if part == "notes" and key == "percent":
            return None
        if key in LATEX_UNESCAPED:
            return "LaTeX output does not escape text (#135)"
    if fmt == "typst" and (
        key in TYPST_UNESCAPED
        or (key in {"star", "block_comment"} and part in {"caption", "model_head"})
    ):
        return "Typst output does not escape this character (#135)"
    return None


def _cases(fmt):
    cases = []
    for part in PARTS:
        for key in STRINGS:
            reason = _known_failure(fmt, part, key)
            marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
            cases.append(pytest.param(part, key, id=f"{part}-{key}", marks=marks))
    return cases


@needs_pdflatex
@pytest.mark.parametrize(("part", "key"), _cases("latex"))
def test_latex_pdf_shows_text(part, key, tmp_path):
    text = STRINGS[key]
    result = compile_pdflatex(_table(part, text), tmp_path, check=False)
    assert result.returncode == 0, result.stdout[-1500:]
    _assert_pdf_text(tmp_path / "out.pdf", text)


@needs_pdflatex
@pytest.mark.xfail(
    reason="The default LaTeX significance note prints ¡ for < with OT1 (#135)",
    raises=AssertionError,
    strict=True,
)
def test_latex_default_significance_note(tmp_path):
    """The generated cutoffs should retain their inequality signs."""
    compile_pdflatex(mt.ETable([_Result()], model_stats=["N"]), tmp_path, check=True)
    _assert_pdf_text(tmp_path / "out.pdf", "* p < 0.1, ** p < 0.05, *** p < 0.01")


@needs_typst
@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/a~b",
        pytest.param(
            "https://example.org/a_b",
            marks=pytest.mark.xfail(
                reason="Typst link target stops at the escaped underscore (#135)",
                raises=AssertionError,
                strict=True,
            ),
        ),
    ],
)
def test_typst_note_link_destination(url, tmp_path):
    """Legacy Typst autolinks can display the full URL but truncate its target."""
    import pdfplumber

    compile_typst(_table("notes", url), tmp_path, check=True)
    path = tmp_path / "out.pdf"
    _assert_pdf_text(path, url)
    with pdfplumber.open(path) as pdf:
        assert url in {link["uri"] for page in pdf.pages for link in page.hyperlinks}


@needs_typst
@pytest.mark.parametrize(("part", "key"), _cases("typst"))
def test_typst_pdf_shows_text(part, key, tmp_path):
    text = STRINGS[key]
    result = compile_typst(_table(part, text), tmp_path, check=False)
    assert result.returncode == 0, result.stderr
    _assert_pdf_text(tmp_path / "out.pdf", text)
