"""Notebook-driven dashboard for the Home Credit Default Risk project.

Run from the repository root:
    streamlit run dashboard/app.py

The dashboard *accepts a Jupyter notebook* (upload one or more .ipynb files, or pick one of the
project notebooks) and builds its views from the notebook's own content:

* KPI cards      <- every output line of the form  `[KPI] name: value`
* Report view    <- markdown cells + rendered outputs, grouped by `##` section headings
* Figures        <- every PNG/JPEG output, captioned with its section
* Tables         <- every HTML table output (pandas DataFrame / Styler), sortable + CSV download
* Leaderboard    <- any table with a ROC-AUC column (or reports/tables/leaderboard.csv)
* Code / Errors  <- code cells and any error outputs
"""
from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
LEADERBOARD_CSV = ROOT / "reports" / "tables" / "leaderboard.csv"
KPI_RE = re.compile(r"^\[KPI\]\s*(.+?):\s*(.+)$", re.MULTILINE)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


# ----------------------------------------------------------------------------------------
# Notebook parsing
# ----------------------------------------------------------------------------------------
@dataclass
class Block:
    kind: str            # markdown | code | image | html | table | text | md_output | error
    content: object
    section: str
    cell: int


@dataclass
class ParsedNotebook:
    name: str
    title: str
    blocks: list = field(default_factory=list)
    kpis: dict = field(default_factory=dict)
    sections: list = field(default_factory=list)
    n_cells: int = 0
    n_code: int = 0
    n_executed: int = 0


def _join(x):
    return "".join(x) if isinstance(x, list) else (x or "")


def _html_to_tables(html: str):
    try:
        return pd.read_html(io.StringIO(html))
    except Exception:  # noqa: BLE001 - not every html output is a table
        return []


@st.cache_data(show_spinner=False)
def parse_notebook(raw: bytes, name: str) -> ParsedNotebook:
    nb = json.loads(raw.decode("utf-8"))
    cells = nb.get("cells", [])
    pn = ParsedNotebook(name=name, title=Path(name).stem.replace("_", " ").title(), n_cells=len(cells))
    section = "Introduction"
    pn.sections.append(section)
    for i, cell in enumerate(cells):
        src = _join(cell.get("source"))
        if cell.get("cell_type") == "markdown":
            for line in src.splitlines():
                if line.startswith("# ") and pn.title == Path(name).stem.replace("_", " ").title():
                    pn.title = line[2:].strip()
                if line.startswith("## "):
                    section = line[3:].strip()
                    if section not in pn.sections:
                        pn.sections.append(section)
            pn.blocks.append(Block("markdown", src, section, i))
            continue
        if cell.get("cell_type") != "code":
            continue
        pn.n_code += 1
        if cell.get("execution_count"):
            pn.n_executed += 1
        pn.blocks.append(Block("code", src, section, i))
        for out in cell.get("outputs", []):
            ot = out.get("output_type")
            if ot == "stream":
                text = _join(out.get("text"))
                for k, v in KPI_RE.findall(text):
                    pn.kpis[k.strip()] = v.strip()
                clean = KPI_RE.sub("", text).strip()
                if clean:
                    pn.blocks.append(Block("text", clean, section, i))
            elif ot in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "image/png" in data or "image/jpeg" in data:
                    b64 = _join(data.get("image/png") or data.get("image/jpeg"))
                    pn.blocks.append(Block("image", base64.b64decode(b64), section, i))
                elif "text/html" in data:
                    html = _join(data["text/html"])
                    tables = _html_to_tables(html) if "<table" in html else []
                    if tables:
                        for t in tables:
                            pn.blocks.append(Block("table", t, section, i))
                    else:
                        pn.blocks.append(Block("html", html, section, i))
                elif "text/markdown" in data:
                    pn.blocks.append(Block("md_output", _join(data["text/markdown"]), section, i))
                elif "text/plain" in data:
                    txt = _join(data["text/plain"])
                    if not txt.startswith(("<Figure", "<matplotlib", "<pandas.io.formats.style", "PosixPath(")):
                        pn.blocks.append(Block("text", txt, section, i))
            elif ot == "error":
                tb = ANSI_RE.sub("", "\n".join(out.get("traceback", [])))
                pn.blocks.append(Block("error", f"{out.get('ename')}: {out.get('evalue')}\n\n{tb}", section, i))
    return pn


def _clean_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(x) for x in c if not str(x).startswith("Unnamed")).strip() for c in df.columns]
    df.columns = [str(c) for c in df.columns]
    if df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: "index"})
    return df


def find_leaderboards(pn: ParsedNotebook):
    out = []
    for b in pn.blocks:
        if b.kind == "table":
            t = _clean_table(b.content)
            if any("ROC-AUC" in c or "roc_auc" in c.lower() or "cv_auc_mean" in c for c in t.columns) and len(t) >= 2:
                out.append((b.section, t))
    return out


# ----------------------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------------------
def render_block(b: Block, show_code: bool, show_text: bool, key: str):
    if b.kind in ("markdown", "md_output"):
        st.markdown(b.content.replace("\\\\", "\\"), unsafe_allow_html=False)
    elif b.kind == "code" and show_code:
        st.code(b.content, language="python")
    elif b.kind == "image":
        st.image(b.content, width="stretch")
    elif b.kind == "table":
        st.dataframe(_clean_table(b.content), width="stretch", hide_index=True)
    elif b.kind == "html":
        st.html(b.content)
    elif b.kind == "text" and show_text:
        st.code(b.content, language="text")
    elif b.kind == "error":
        st.error(b.content[:3000])


def kpi_cards(kpis: dict, per_row: int = 4):
    items = list(kpis.items())
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (k, v) in zip(cols, items[start:start + per_row]):
            col.metric(k, v)


def leaderboard_view(df: pd.DataFrame, key: str):
    df = _clean_table(df)
    auc_col = next((c for c in ["ROC-AUC Test", "cv_auc_mean", "val_auc"] if c in df.columns), None)
    name_col = next((c for c in ["Model", "model", "strategy", "feature set", "index"] if c in df.columns), df.columns[0])
    st.dataframe(df, width="stretch", hide_index=True)
    if auc_col:
        d = df[[name_col, auc_col]].copy()
        d[auc_col] = pd.to_numeric(d[auc_col], errors="coerce")
        d = d.dropna()
        lo = max(0.0, d[auc_col].min() - 0.03)
        chart = (alt.Chart(d).mark_bar().encode(
            x=alt.X(f"{auc_col}:Q", scale=alt.Scale(domain=[lo, min(1.0, d[auc_col].max() + 0.01)]), title=auc_col),
            y=alt.Y(f"{name_col}:N", sort="-x", title=None),
            color=alt.Color(f"{auc_col}:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=list(d.columns)).properties(height=32 * len(d) + 40))
        st.altair_chart(chart, width="stretch")
    st.download_button("Download table as CSV", df.to_csv(index=False).encode(), file_name=f"{key}.csv", key=f"dl_{key}")


# ----------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------
st.set_page_config(page_title="Home Credit Studio · 23F-0690 & 23F-0704", page_icon="🏦", layout="wide", initial_sidebar_state="expanded")
import theme
theme.inject()
theme.hero()
theme.sidebar_badge()
st.caption("Upload any project notebook (.ipynb). KPIs, sections, figures, tables and leaderboards are extracted from the notebook itself.")

with st.sidebar:
    st.header("1 · Load notebooks")
    uploads = st.file_uploader("Upload executed notebook(s)", type=["ipynb"], accept_multiple_files=True)
    local = sorted(NB_DIR.glob("*.ipynb")) if NB_DIR.exists() else []
    use_local = st.checkbox(f"Also load project notebooks ({len(local)} found in notebooks/)", value=not uploads and bool(local))
    st.header("2 · Display options")
    show_code = st.toggle("Show code cells", value=False)
    show_text = st.toggle("Show printed text output", value=True)

sources = [(u.name, u.getvalue()) for u in (uploads or [])]
if use_local:
    sources += [(p.name, p.read_bytes()) for p in local if p.name not in {n for n, _ in sources}]

if not sources:
    st.info("⬅️ Upload a notebook (e.g. `05_evaluation_explainability.ipynb`) or tick *Also load project notebooks* in the sidebar.")
    st.stop()

parsed = []
for name, raw in sources:
    try:
        parsed.append(parse_notebook(raw, name))
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Could not parse {name}: {e}")
if not parsed:
    st.stop()

with st.sidebar:
    st.header("3 · Choose view")
    options = ["Project overview"] + [p.name for p in parsed] if len(parsed) > 1 else [parsed[0].name]
    choice = st.radio("Notebook", options, label_visibility="collapsed")

# ---------------- Overview across all loaded notebooks ----------------
if choice == "Project overview":
    st.subheader("Project overview")
    summary = pd.DataFrame([{
        "notebook": p.name, "title": p.title, "sections": len(p.sections) - 1, "code cells": p.n_code,
        "executed": f"{p.n_executed}/{p.n_code}", "figures": sum(b.kind == "image" for b in p.blocks),
        "tables": sum(b.kind == "table" for b in p.blocks), "KPIs": len(p.kpis),
        "errors": sum(b.kind == "error" for b in p.blocks)} for p in parsed])
    st.dataframe(summary, width="stretch", hide_index=True)
    for p in parsed:
        if p.kpis:
            with st.expander(f"KPIs — {p.title}", expanded=True):
                kpi_cards(p.kpis)
    boards = [(p.name, s, t) for p in parsed for s, t in find_leaderboards(p) if "ROC-AUC Test" in t.columns]
    if boards:
        st.subheader("🏆 Model leaderboard")
        leaderboard_view(boards[-1][2], "overview_leaderboard")
    elif LEADERBOARD_CSV.exists():
        st.subheader("🏆 Model leaderboard (reports/tables/leaderboard.csv)")
        leaderboard_view(pd.read_csv(LEADERBOARD_CSV), "overview_leaderboard_csv")
    st.stop()

# ---------------- Single-notebook views ----------------
pn = next(p for p in parsed if p.name == choice)
st.header(pn.title)
n_err = sum(b.kind == "error" for b in pn.blocks)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Code cells", pn.n_code)
c2.metric("Executed", f"{pn.n_executed}/{pn.n_code}")
c3.metric("Figures", sum(b.kind == "image" for b in pn.blocks))
c4.metric("Tables", sum(b.kind == "table" for b in pn.blocks))
c5.metric("Errors", n_err)
if pn.n_executed < pn.n_code:
    st.warning("This notebook is not fully executed — outputs may be missing. Run all cells and re-upload.")
if pn.kpis:
    st.subheader("Key results")
    kpi_cards(pn.kpis)

tab_names = ["📖 Report", "📊 Figures", "📋 Tables", "🏆 Leaderboard", "💻 Code"] + (["⚠️ Errors"] if n_err else [])
tabs = st.tabs(tab_names)

with tabs[0]:
    secs = pn.sections if len(pn.sections) > 1 else ["Introduction"]
    pick = st.selectbox("Jump to section", ["All sections"] + secs, key="sec")
    for j, b in enumerate(pn.blocks):
        if pick == "All sections" or b.section == pick:
            render_block(b, show_code, show_text, key=f"r{j}")

with tabs[1]:
    imgs = [b for b in pn.blocks if b.kind == "image"]
    if not imgs:
        st.info("No figures in this notebook.")
    cols_per_row = st.slider("Figures per row", 1, 3, 2, key="fpr") if imgs else 2
    for start in range(0, len(imgs), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, b in zip(cols, imgs[start:start + cols_per_row]):
            col.image(b.content, caption=f"{b.section} (cell {b.cell})", width="stretch")

with tabs[2]:
    tbls = [b for b in pn.blocks if b.kind == "table"]
    if not tbls:
        st.info("No tables in this notebook.")
    for j, b in enumerate(tbls):
        t = _clean_table(b.content)
        with st.expander(f"{b.section} — table {j + 1} ({t.shape[0]} × {t.shape[1]})", expanded=j < 3):
            st.dataframe(t, width="stretch", hide_index=True)
            st.download_button("CSV", t.to_csv(index=False).encode(), file_name=f"{Path(pn.name).stem}_table{j + 1}.csv", key=f"t{j}")

with tabs[3]:
    boards = find_leaderboards(pn)
    if boards:
        labels = [f"{s} — table {k + 1}" for k, (s, _) in enumerate(boards)]
        default = next((k for k, (_, t) in enumerate(boards) if "ROC-AUC Test" in t.columns), len(boards) - 1)
        k = st.selectbox("Model-comparison tables found in this notebook", range(len(boards)), index=default,
                         format_func=lambda i: labels[i])
        leaderboard_view(boards[k][1], f"lb_{k}")
    elif LEADERBOARD_CSV.exists():
        st.info("This notebook has no model-comparison table; showing the saved project leaderboard.")
        leaderboard_view(pd.read_csv(LEADERBOARD_CSV), "lb_csv")
    else:
        st.info("No leaderboard found. Upload `05_evaluation_explainability.ipynb` (or `04_classification_modeling.ipynb`).")

with tabs[4]:
    for b in pn.blocks:
        if b.kind == "code":
            st.caption(f"Cell {b.cell} · {b.section}")
            st.code(b.content, language="python")

if n_err:
    with tabs[5]:
        for b in pn.blocks:
            if b.kind == "error":
                st.error(f"Cell {b.cell} · {b.section}")
                st.code(b.content, language="text")

theme.footer()
