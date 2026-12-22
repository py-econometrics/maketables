"""Tests for MTable: captions, notes, row groups, save/update and display."""
# ruff: noqa: SLF001

import json
from unittest import mock

import pandas as pd
import pytest
from docx import Document

import maketables as mt
from maketables import MTable


def _frame(*, grouped=False, spanners=False):
    cols = ["(1)", "(2)", "(3)"]
    if spanners:
        cols = pd.MultiIndex.from_tuples(
            [("Wage", "(1)"), ("Wage", "(2)"), ("Hours", "(3)")]
        )
    index = ["alpha", "beta", "gamma", "delta"]
    if grouped:
        index = pd.MultiIndex.from_tuples(
            [("Coefs", "alpha"), ("Coefs", "beta"), ("Stats", "gamma"), ("Stats", "d")]
        )
    return pd.DataFrame(
        [
            ["1.0", "2.0", "3.0"],
            ["0.1", "0.2", "0.3"],
            ["10", "20", "30"],
            ["a", "b", "c"],
        ],
        index=index,
        columns=cols,
    )


def _table(*, grouped=False, spanners=False, **kwargs):
    kwargs.setdefault("caption", "My caption")
    kwargs.setdefault("tab_label", "tab:mine")
    kwargs.setdefault("notes", "First note.\nSecond note.")
    return MTable(_frame(grouped=grouped, spanners=spanners), **kwargs)


@pytest.mark.parametrize("fmt", ["tex", "typst"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("spanners", [False, True])
def test_text_formats_contain_caption_notes_and_cells(fmt, grouped, spanners):
    out = _table(grouped=grouped, spanners=spanners).make(type=fmt)
    assert "My caption" in out
    assert "First note." in out
    assert "Second note." in out
    assert "tab:mine" in out
    assert "alpha" in out
    if grouped:
        assert "Coefs" in out
        assert "Stats" in out
    if spanners:
        assert "Wage" in out
        assert "Hours" in out


@pytest.mark.parametrize("fmt", ["tex", "typst"])
def test_rgroup_display_off_hides_group_names(fmt):
    out = _table(grouped=True, rgroup_display=False).make(type=fmt)
    assert "Coefs" not in out
    assert "Stats" not in out


@pytest.mark.parametrize("sep", ["tb", "t", "b", ""])
@pytest.mark.parametrize("fmt", ["tex", "typst", "gt", "docx"])
def test_rgroup_sep_variants_render(fmt, sep):
    out = _table(grouped=True, spanners=True, rgroup_sep=sep).make(type=fmt)
    assert out is not None


def test_no_caption_no_notes():
    t = _table(caption=None, notes="", tab_label=None)
    assert "\\caption" not in t.make(type="tex")
    assert "caption" not in t.make(type="typst")
    doc = t.make(type="docx")
    assert not any(p.style.name == "Caption" for p in doc.paragraphs)


@pytest.mark.parametrize("fmt", ["tex", "typst", "gt", "docx"])
def test_notes_none_is_accepted_by_every_format(fmt):
    assert _table(notes=None).make(type=fmt) is not None


def test_docx_notes_none_matches_empty_notes():
    def cells(doc):
        return [[c.text for c in row.cells] for row in doc.tables[0].rows]

    with_none = _table(notes=None).make(type="docx")
    with_empty = _table(notes="").make(type="docx")
    assert cells(with_none) == cells(with_empty)


def test_etable_docx_notes(fitted_model):
    def note(**kwargs):
        doc = mt.ETable(fitted_model, **kwargs).make(type="docx")
        return doc.tables[0].rows[-1].cells[0].text

    default = note()
    assert "Significance levels" in default
    assert note(notes="") == default
    assert note(notes=None) == ""
    assert note(notes="Source: Census") == "Source: Census"


def test_gt_output_has_caption_notes_and_groups():
    html = _table(grouped=True, spanners=True).make(type="html")
    assert "My caption" in html
    assert "First note." in html
    assert "Second note." in html
    assert "Coefs" in html
    assert "Wage" in html


def test_gt_style_options():
    t = _table(grouped=True, spanners=True)
    gt = t.make(
        type="gt",
        gt_style={
            "align": "center",
            "table_width": "80%",
            "first_col_width": "150px",
            "table_font_size_all": "12px",
        },
    )
    html = gt.as_raw_html()
    assert "80%" in html
    assert "150px" in html


def test_tex_style_options():
    out = _table(grouped=True, spanners=True).make(
        type="tex",
        tex_style={
            "tab_width": r"0.8\textwidth",
            "first_col_width": "3cm",
            "texlocation": "htbp",
            "data_align": "c",
        },
    )
    assert "tabularx" in out
    assert "3cm" in out
    assert "htbp" in out
    out = _table().make(type="tex", tex_style={"tab_width": "\\linewidth"})
    assert "tabularx" in out


def test_typst_style_options():
    out = _table(grouped=True, spanners=True).make(
        type="typst",
        typst_style={"first_col_width": "2.5cm", "notes_font_size": "9pt"},
    )
    assert "2.5cm" in out
    assert "9pt" in out


def test_special_characters_in_typst_and_docx():
    df = pd.DataFrame({"a_b": ["50% & $x$ #1 _y_"]}, index=["r_1"])
    t = MTable(df, caption="Cap & 100%", notes="Note #1 & more")
    assert "r\\_1" in t.make(type="typst")
    assert "\\#" in t.make(type="typst")
    assert t.make(type="docx").tables[0].cell(1, 1).text


def test_linebreaks_in_cells():
    df = pd.DataFrame({"A": ["x<br>y"]}, index=["row<br>two"])
    t = MTable(df, notes="n1<br>n2")
    for fmt in ("tex", "typst", "gt", "docx"):
        assert t.make(type=fmt) is not None


def test_empty_cells_and_nan():
    df = pd.DataFrame({"A": ["", None], "B": ["1", "2"]}, index=["a", "b"])
    t = MTable(df)
    for fmt in ("tex", "typst", "gt", "docx"):
        assert t.make(type=fmt) is not None


def test_constructor_validation():
    with pytest.raises(TypeError):
        MTable([[1, 2]])
    idx = pd.MultiIndex.from_tuples([("a", "b", "c")])
    with pytest.raises(ValueError, match="at most two levels"):
        MTable(pd.DataFrame({"x": [1]}, index=idx))


def test_make_rejects_unknown_type():
    with pytest.raises(ValueError, match="types must be"):
        _table().make(type="pdf")


def test_call_is_make():
    t = _table()
    assert t(type="tex") == t.make(type="tex")
    assert repr(t) == ""


def test_default_paths_forms(tmp_path):
    assert _table(default_paths=str(tmp_path)).default_paths["tex"] == str(tmp_path)
    d = {"tex": str(tmp_path)}
    assert _table(default_paths=d).default_paths == d
    assert _table(default_paths=None).default_paths == {}


# ---------------------------------------------------------------- docx


def test_docx_caption_notes_and_table():
    doc = _table(grouped=True, spanners=True).make(type="docx")
    texts = [p.text for p in doc.paragraphs]
    assert any("My caption" in x for x in texts)
    table = doc.tables[0]
    cell_text = " ".join(c.text for row in table.rows for c in row.cells)
    assert "Coefs" in cell_text
    assert "Wage" in cell_text
    assert "alpha" in cell_text
    assert "First note." in cell_text


def test_docx_style_options():
    doc = _table(grouped=True).make(
        type="docx",
        docx_style={
            "first_col_width": "3cm",
            "font_name": "Arial",
            "font_size_pt": 9,
            "caption_align": "center",
            "notes_align": "right",
            "align_center_cells": False,
        },
    )
    assert doc.tables
    for align in ("left", "right"):
        _table().make(type="docx", docx_style={"caption_align": align})


# ---------------------------------------------------------------- save


@pytest.mark.parametrize("type_", ["tex", "typst", "html", "docx"])
def test_save_writes_file_with_extension_added(tmp_path, type_):
    t = _table(grouped=True)
    result = t.save(type=type_, file_name=str(tmp_path / "out"))
    assert result is not None  # show=True returns GT
    path = tmp_path / ("out." + type_)
    assert path.exists()
    if type_ == "docx":
        assert Document(str(path)).tables
    elif type_ in ("tex", "typst"):
        assert path.read_text() == t.make(type=type_)
    else:
        assert "My caption" in path.read_text()


def test_save_show_false_returns_none(tmp_path):
    assert _table().save("tex", str(tmp_path / "a.tex"), show=False) is None


def test_save_uses_default_path_and_tab_label(tmp_path):
    t = _table(default_paths=str(tmp_path) + "/", tab_label="mylabel.tex")
    t.save("tex", show=False)
    assert (tmp_path / "mylabel.tex").exists()


def test_save_relative_name_joins_default_path(tmp_path):
    t = _table(default_paths={"tex": str(tmp_path)})
    t.save("tex", "rel.tex", show=False)
    assert (tmp_path / "rel.tex").exists()


@pytest.mark.parametrize("type_", ["tex", "typst", "html", "docx"])
@pytest.mark.parametrize("trailing_sep", [True, False])
def test_save_default_path_without_file_name(
    tmp_path, monkeypatch, type_, trailing_sep
):
    # file_name=None: the file is <default path>/<tab_label>.<type>, whether the
    # default path is relative or absolute and with or without a trailing "/".
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    sep = "/" if trailing_sep else ""
    for default in ("out" + sep, str(tmp_path / "out") + sep):
        t = _table(default_paths=default, tab_label="tab1")
        t.save(type_, show=False, replace=True)
        assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [f"tab1.{type_}"]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_save_bare_name_uses_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    table = _table(default_paths=None)
    table.save(type="tex", file_name="results.tex", show=False)
    assert (tmp_path / "results.tex").read_text() == table.make(type="tex")
    with pytest.raises(ValueError, match="already exists"):
        table.save(type="tex", file_name="results.tex", show=False)


def test_save_absolute_name_overrides_default_directory(tmp_path):
    target = tmp_path / "results.tex"
    table = _table(default_paths=str(tmp_path / "other"))
    table.save("tex", str(target), show=False)
    assert target.read_text() == table.make(type="tex")


def test_save_respects_default_replace_class_attribute(tmp_path, monkeypatch):
    target = tmp_path / "x.tex"
    target.write_text("old")
    monkeypatch.setattr(MTable, "DEFAULT_REPLACE", True)
    _table().save("tex", str(target), show=False)
    assert target.read_text() != "old"
    target.write_text("old")
    with pytest.raises(ValueError, match="already exists"):
        _table().save("tex", str(target), show=False, replace=False)


def test_save_errors(tmp_path):
    with pytest.raises(ValueError, match="types must be"):
        _table().save(type="pdf", file_name="x")
    with pytest.raises(ValueError, match="tab_label"):
        _table(tab_label=None).save("tex")
    with pytest.raises(ValueError, match="Default path"):
        _table(default_paths=None).save("tex")
    target = tmp_path / "x.tex"
    target.write_text("old")
    with pytest.raises(ValueError, match="already exists"):
        _table().save("tex", str(target), replace=False)
    _table().save("tex", str(target), replace=True, show=False)
    assert target.read_text() != "old"
    with pytest.raises(ValueError, match="not a valid path"):
        _table().save("tex", str(tmp_path / "missing" / "x.tex"))


# ---------------------------------------------------------------- update


def test_update_tex_creates_appends_and_replaces(tmp_path):
    f = tmp_path / "doc.tex"
    _table(tab_label="tab:one").update_tex(str(f))
    assert "\\label{tab:one}" in f.read_text()
    _table(tab_label="tab:two", caption="Second").update_tex(str(f))
    both = f.read_text()
    assert "tab:one" in both
    assert "tab:two" in both
    _table(tab_label="tab:one", caption="Replaced").update_tex(str(f))
    again = f.read_text()
    assert again.count("\\label{tab:one}") == 1
    assert "Replaced" in again
    assert "tab:two" in again


def test_update_tex_inserts_before_end_document(tmp_path):
    f = tmp_path / "doc.tex"
    f.write_text("\\begin{document}\nHello\n\\end{document}\n")
    _table().update_tex(str(f))
    text = f.read_text()
    assert text.index("\\label{tab:mine}") < text.index("\\end{document}")
    f.write_text("\\begin{document}\nHello\n\n\\end{document}\n")
    _table(tab_label="tab:b").update_tex(str(f))
    assert "tab:b" in f.read_text()
    f.write_text("\\begin{document}\nHello\\end{document}\n")
    _table(tab_label="tab:c").update_tex(str(f))
    assert "tab:c" in f.read_text()


def test_update_tex_appends_with_spacing(tmp_path):
    f = tmp_path / "doc.tex"
    f.write_text("text")
    _table().update_tex(str(f))
    assert f.read_text().startswith("text\n\n")
    f.write_text("text\n")
    _table(tab_label="tab:b").update_tex(str(f))
    assert f.read_text().startswith("text\n\n")


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("", ""),
        ("", "\n"),
        ("\\begin{document}\nBefore.\n\n", "\nAfter.\n\\end{document}\n"),
    ],
)
def test_update_tex_replaces_table_in_place(tmp_path, prefix, suffix):
    # save(type="tex") writes no trailing newline after \end{table}; the
    # replacement must not depend on one, and must keep surrounding text as is.
    f = tmp_path / "doc.tex"
    f.write_text(prefix + _table(caption="Old").make(type="tex") + suffix)
    new = _table(caption="New")
    new.update_tex(str(f))
    assert f.read_text() == prefix + new.make(type="tex") + suffix


def test_update_tex_after_save(tmp_path):
    f = tmp_path / "doc.tex"
    _table(caption="Old").save("tex", str(f), show=False)
    _table(caption="New").update_tex(str(f))
    text = f.read_text()
    assert text.count("\\begin{table}") == 1
    assert "Old" not in text
    assert "New" in text


def test_update_tex_defaults_and_errors(tmp_path):
    t = _table(default_paths=str(tmp_path), tab_label="lbl")
    t.update_tex()
    assert (tmp_path / "lbl.tex").exists()
    t.update_tex("rel", tab_label="tab:x", tex_style={"texlocation": "h"})
    assert (tmp_path / "rel.tex").exists()
    assert t.tab_label == "lbl"
    assert t.update_tex("rel2.tex", show=True) is not None
    with pytest.raises(ValueError, match="tab_label"):
        _table(tab_label=None).update_tex(str(tmp_path / "a.tex"))
    with pytest.raises(ValueError, match="Default path"):
        _table(default_paths=None).update_tex()
    with pytest.raises(ValueError, match=r"\.tex extension"):
        _table().update_tex(str(tmp_path / "a.txt"))
    with pytest.raises(ValueError, match="not a valid path"):
        _table().update_tex(str(tmp_path / "nope" / "a.tex"))


def test_update_typst_creates_appends_and_replaces(tmp_path):
    f = tmp_path / "doc.typ"
    _table(tab_label="tab:one").update_typst(str(f))
    assert "<tab:one>" in f.read_text()
    _table(tab_label="tab:two", caption="Second").update_typst(str(f))
    both = f.read_text()
    assert "<tab:one>" in both
    assert "<tab:two>" in both
    _table(tab_label="tab:one", caption="Replaced").update_typst(str(f))
    again = f.read_text()
    assert again.count("<tab:one>") == 1
    assert "Replaced" in again
    assert "<tab:two>" in again


def test_update_typst_appends_to_existing_text(tmp_path):
    f = tmp_path / "doc.typ"
    f.write_text("= Heading")
    _table().update_typst(str(f))
    assert f.read_text().startswith("= Heading\n\n")
    f.write_text("= Heading\n")
    _table(tab_label="tab:b").update_typst(str(f))
    assert f.read_text().startswith("= Heading\n\n")


def test_update_typst_defaults_and_errors(tmp_path):
    t = _table(default_paths=str(tmp_path), tab_label="lbl")
    t.update_typst()
    assert (tmp_path / "lbl.typ").exists()
    t.update_typst(
        "rel.typst", tab_label="tab:x", typst_style={"notes_font_size": "8pt"}
    )
    assert (tmp_path / "rel.typst").exists()
    assert t.update_typst("rel2", show=True) is not None
    with pytest.raises(ValueError, match="tab_label"):
        _table(tab_label=None).update_typst(str(tmp_path / "a.typ"))
    with pytest.raises(ValueError, match="Default path"):
        _table(default_paths=None).update_typst()
    with pytest.raises(ValueError, match="extension"):
        _table().update_typst(str(tmp_path / "a.txt"))
    with pytest.raises(ValueError, match="not a valid path"):
        _table().update_typst(str(tmp_path / "nope" / "a.typ"))


def test_update_docx_creates_appends_and_replaces(tmp_path):
    f = tmp_path / "doc.docx"
    _table(caption="First").update_docx(str(f))
    assert len(Document(str(f)).tables) == 1
    _table(caption="Second").update_docx(str(f))
    assert len(Document(str(f)).tables) == 2
    _table(caption="Replaced").update_docx(str(f), tab_num=1)
    doc = Document(str(f))
    assert len(doc.tables) == 2
    assert any("Replaced" in p.text for p in doc.paragraphs)
    assert not any("First" in p.text for p in doc.paragraphs)
    # out-of-range tab_num appends
    _table().update_docx(str(f), tab_num=9)
    assert len(Document(str(f)).tables) == 3


def _ncol_table(tag, ncol):
    return MTable(pd.DataFrame({f"c{j}": [tag] for j in range(ncol)}, index=["row"]))


@pytest.mark.parametrize("tab_num", [0, -1, -5])
def test_update_docx_non_positive_tab_num_appends(tmp_path, tab_num):
    # tab_num is 1-based; anything outside 1..n_tables appends.
    f = tmp_path / "doc.docx"
    _ncol_table("FIRST", 2).update_docx(str(f))
    _ncol_table("LAST", 2).update_docx(str(f))
    _ncol_table("NEW", 2).update_docx(str(f), tab_num=tab_num)
    assert [t.cell(1, 1).text for t in Document(str(f)).tables] == [
        "FIRST",
        "LAST",
        "NEW",
    ]


@pytest.mark.parametrize(("old_ncol", "new_ncol"), [(2, 3), (3, 1), (2, 2)])
def test_update_docx_replaced_table_matches_fresh_table(tmp_path, old_ncol, new_ncol):
    # Replacing a table must give the same table as appending one, whatever
    # the width of the table it replaces.
    f = tmp_path / "doc.docx"
    _ncol_table("BEFORE", 1).update_docx(str(f))
    _ncol_table("OLD", old_ncol).update_docx(str(f))
    _ncol_table("AFTER", 1).update_docx(str(f))
    _ncol_table("NEW", new_ncol).update_docx(str(f), tab_num=2)
    fresh = tmp_path / "fresh.docx"
    _ncol_table("NEW", new_ncol).update_docx(str(fresh))
    tables = Document(str(f)).tables
    assert [t.cell(1, 1).text for t in tables] == ["BEFORE", "NEW", "AFTER"]
    assert tables[1]._tbl.xml == Document(str(fresh)).tables[0]._tbl.xml


def test_update_docx_replace_without_caption(tmp_path):
    f = tmp_path / "doc.docx"
    _table(caption=None).update_docx(str(f))
    _table(caption=None, notes="").update_docx(str(f), tab_num=1)
    assert len(Document(str(f)).tables) == 1


def test_update_docx_defaults_and_errors(tmp_path):
    t = _table(default_paths=str(tmp_path))
    t.update_docx("rel", docx_style={"font_size_pt": 8})
    assert (tmp_path / "rel.docx").exists()
    assert t.update_docx("rel2.docx", show=True) is not None
    with pytest.raises(ValueError, match="file_name must be provided"):
        t.update_docx()
    with pytest.raises(ValueError, match=r"\.docx extension"):
        _table().update_docx(str(tmp_path / "a.txt"))
    with pytest.raises(ValueError, match="not a valid path"):
        _table().update_docx(str(tmp_path / "nope" / "a.docx"))


# ---------------------------------------------------------------- display


def _write_info(tmp_path, monkeypatch, base, target=None):
    ident = {"base-format": base}
    if target is not None:
        ident["target-format"] = target
    info = tmp_path / "info.json"
    info.write_text(json.dumps({"format": {"identifier": ident}}), encoding="utf-8")
    monkeypatch.setenv("QUARTO_EXECUTE_INFO", str(info))


def test_quarto_without_context_falls_back_to_gt(monkeypatch):
    monkeypatch.delenv("QUARTO_EXECUTE_INFO", raising=False)
    t = _table()
    assert t._resolve_quarto_output_type() == "gt"
    assert type(t.make(type="quarto")).__name__ == "GT"


def test_quarto_missing_or_invalid_info_falls_back(tmp_path, monkeypatch):
    t = _table()
    monkeypatch.setenv("QUARTO_EXECUTE_INFO", str(tmp_path / "missing.json"))
    assert t._resolve_quarto_output_type() == "gt"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("QUARTO_EXECUTE_INFO", str(bad))
    assert t._resolve_quarto_output_type() == "gt"
    monkeypatch.setenv("QUARTO_EXECUTE_INFO", str(tmp_path))  # a directory
    assert t._resolve_quarto_output_type() == "gt"


@pytest.mark.parametrize(
    ("base", "target", "expected"),
    [
        ("html", None, "html"),
        ("html", "html", "html"),
        ("latex", "latex", "tex"),
        ("pdf", None, "tex"),
        ("latex", "typst", "typst"),
        ("typst", None, "typst"),
        ("docx", None, "docx"),
        ("epub", None, "gt"),
        ("epub", "docx", "docx"),
    ],
)
def test_quarto_resolution(tmp_path, monkeypatch, base, target, expected):
    _write_info(tmp_path, monkeypatch, base, target)
    assert _table()._resolve_quarto_output_type() == expected


def test_quarto_make_per_target(tmp_path, monkeypatch):
    t = _table()
    _write_info(tmp_path, monkeypatch, "html")
    html = t.make(type="quarto")
    assert isinstance(html, str)
    assert "<table" in html

    _write_info(tmp_path, monkeypatch, "latex")
    tex = t.make(type="quarto")
    assert str(tex) == t.make(type="tex")
    bundle = tex._repr_mimebundle_()
    assert bundle["text/latex"] == str(tex)
    assert bundle["text/markdown"].startswith("```{=latex}")

    _write_info(tmp_path, monkeypatch, "typst")
    typ = t.make(type="quarto")
    bundle = typ._repr_mimebundle_()
    assert bundle["text/typst"] == str(typ)
    assert bundle["text/markdown"].startswith("```{=typst}")

    _write_info(tmp_path, monkeypatch, "docx")
    assert t.make(type="quarto").tables

    _write_info(tmp_path, monkeypatch, "epub")
    assert type(t.make(type="quarto")).__name__ == "GT"


def test_make_without_type_displays_bundle():
    t = _table()
    with mock.patch("maketables.mtable.display") as disp:
        assert t.make() is None
    (bundle,) = disp.call_args.args
    assert set(bundle) == {"text/html", "text/markdown", "text/latex", "text/typst"}
    assert disp.call_args.kwargs == {"raw": True}


def test_ipython_display_hook():
    t = _table()
    with mock.patch("maketables.mtable.display") as disp:
        t._ipython_display_()
    assert disp.call_args.kwargs == {"raw": True}


def test_display_styles_flow_into_bundle():
    t = _table(typst_style={"notes_font_size": "7pt"}, tex_style={"texlocation": "b"})
    bundle = t._repr_mimebundle_()
    assert "7pt" in bundle["text/typst"]
    assert "[b]" in bundle["text/latex"]


def test_public_export():
    assert mt.MTable is MTable


# ---------------------------------------------------------- unknown keywords


@pytest.mark.parametrize("cls", ["MTable", "ETable", "DTable", "BTable"])
def test_constructors_reject_unknown_keyword(cls, fitted_model, simple_df):
    args = {
        "MTable": (_frame(),),
        "ETable": (fitted_model,),
        "DTable": (simple_df, ["x"]),
        "BTable": (simple_df, ["x"]),
    }[cls]
    extra = {"group": "group"} if cls == "BTable" else {}
    with pytest.raises(TypeError, match="captoin"):
        getattr(mt, cls)(*args, captoin="x", **extra)


@pytest.mark.parametrize("cls", ["MTable", "ETable", "DTable", "BTable"])
def test_constructors_forward_documented_keywords(cls, fitted_model, simple_df):
    args = {
        "MTable": (_frame(),),
        "ETable": (fitted_model,),
        "DTable": (simple_df, ["x"]),
        "BTable": (simple_df, ["x"]),
    }[cls]
    extra = {"group": "group"} if cls == "BTable" else {}
    t = getattr(mt, cls)(
        *args,
        caption="Cap",
        tab_label="tab:x",
        rgroup_sep="t",
        default_paths="out/",
        tex_style={"tabcolsep": "9pt"},
        **extra,
    )
    assert (t.caption, t.tab_label, t.rgroup_sep) == ("Cap", "tab:x", "t")
    assert t.default_paths["tex"] == "out/"
    assert t._display_styles["tex_style"] == {"tabcolsep": "9pt"}


@pytest.mark.parametrize("type_", ["gt", "tex", "typst", "docx", "html", "quarto"])
def test_make_rejects_unknown_keyword(type_):
    with pytest.raises(TypeError, match="tex_styel"):
        _table().make(type_, tex_styel={"tabcolsep": "9pt"})


def test_make_accepts_style_keywords():
    t = _table()
    assert "9pt" in t.make("tex", tex_style={"tabcolsep": "9pt"})
    assert "50%" in t.make("html", gt_style={"table_width": "50%"})


@pytest.mark.parametrize(
    ("target", "style"),
    [
        ("tex", "gt_style"),
        ("typst", "docx_style"),
        ("docx", "tex_style"),
        ("gt", "tex_style"),
        ("html", "typst_style"),
        (None, "docx_style"),
    ],
)
def test_make_rejects_unrelated_styles(target, style):
    with pytest.raises(TypeError, match=style):
        _table().make(target, **{style: {}})


def test_quarto_styles_follow_target(monkeypatch):
    table = _table()
    monkeypatch.setattr(table, "_resolve_quarto_output_type", lambda: "tex")
    with pytest.raises(TypeError, match="gt_style"):
        table.make("quarto", gt_style={})
    assert "9pt" in table.make("quarto", tex_style={"tabcolsep": "9pt"})


def test_make_styles_apply_only_to_current_display():
    table = _table(tex_style={"texlocation": "b"})
    with mock.patch("maketables.mtable.display") as disp:
        table.make(
            tex_style={"tabcolsep": "9pt"},
            gt_style={"table_width": "57%"},
            typst_style={"notes_font_size": "7pt"},
        )
    bundle = disp.call_args.args[0]
    assert "9pt" in bundle["text/latex"]
    assert "[b]" in bundle["text/latex"]
    assert "57%" in bundle["text/html"]
    assert "7pt" in bundle["text/typst"]
    assert "9pt" not in table._repr_mimebundle_()["text/latex"]


@pytest.mark.parametrize("target", ["tex", "docx", "typst"])
def test_unused_preview_style_preserves_file(tmp_path, target):
    path = tmp_path / f"existing.{target}"
    path.write_text("original")
    table = _table()
    with pytest.raises(TypeError, match="gt_style"):
        table.save(target, str(path), replace=True, show=False, gt_style={})
    with pytest.raises(TypeError, match="gt_style"):
        getattr(table, f"update_{target}")(str(path), show=False, gt_style={})
    assert path.read_text() == "original"


@pytest.mark.parametrize("target", ["tex", "docx", "typst"])
def test_update_styles_preview_only_when_shown(tmp_path, target):
    path = tmp_path / f"table.{target}"
    update = getattr(_table(), f"update_{target}")
    shown = update(str(path), show=True, gt_style={"table_width": "57%"})
    assert "57%" in shown.as_raw_html()
    assert path.exists()


def test_save_styles_follow_outputs(tmp_path):
    path = tmp_path / "t.html"
    with pytest.raises(TypeError, match="tex_style"):
        _table().save("html", str(path), tex_style={})
    assert not path.exists()
    assert (
        _table().save("html", str(path), show=False, gt_style={"table_width": "57%"})
        is None
    )
    assert "57%" in path.read_text()


@pytest.mark.parametrize("type_", ["tex", "typst", "docx", "html"])
def test_save_rejects_unknown_keyword(tmp_path, type_):
    with pytest.raises(TypeError, match="gt_stlye"):
        _table().save(type_, file_name=str(tmp_path / "t"), gt_stlye={})
    assert not list(tmp_path.iterdir())


def test_save_accepts_style_keywords(tmp_path):
    shown = _table().save(
        "tex",
        file_name=str(tmp_path / "t"),
        tex_style={"tabcolsep": "9pt"},
        gt_style={"table_width": "50%"},
    )
    assert "9pt" in (tmp_path / "t.tex").read_text()
    assert "50%" in shown.as_raw_html()


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("update_tex", ".tex"), ("update_typst", ".typ"), ("update_docx", ".docx")],
)
def test_update_rejects_unknown_keyword(tmp_path, method, suffix):
    with pytest.raises(TypeError, match="shwo"):
        getattr(_table(), method)(file_name=str(tmp_path / f"t{suffix}"), shwo=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("cls", ["ETable", "DTable", "DTable_byrow", "BTable"])
def test_subclasses_forward_rgroup_display(cls, value, fitted_model, simple_df):
    """rgroup_display, documented as a forwarded keyword, overrides the default."""
    if cls == "ETable":
        t = mt.ETable(fitted_model, rgroup_display=value)
    elif cls == "DTable":
        t = mt.DTable(simple_df, ["x"], rgroup_display=value)
    elif cls == "DTable_byrow":
        t = mt.DTable(simple_df, ["x"], byrow="group", rgroup_display=value)
    else:
        t = mt.BTable(simple_df, ["x"], group="group", rgroup_display=value)
    assert t.rgroup_display is value


def test_subclass_rgroup_display_defaults(fitted_model, simple_df):
    assert mt.ETable(fitted_model).rgroup_display is False
    assert mt.DTable(simple_df, ["x"]).rgroup_display is False
    assert mt.DTable(simple_df, ["x"], byrow="group").rgroup_display is True
