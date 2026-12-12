"""Small helpers shared by notebooks: figure/table saving and KPI logging.

KPIs are printed as `[KPI] <name>: <value>` lines. The dashboard (dashboard/app.py) scans
notebook outputs for that pattern and shows them as metric cards, and they are also
persisted to reports/metrics.json for the PDF report.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config as C

METRICS_FILE = C.REPORTS / "metrics.json"


def setup_plotting():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 130, "axes.titleweight": "bold"})
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.width", 160)


def savefig(fig, name: str):
    path = C.FIGURES / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")


def save_table(df: pd.DataFrame, name: str, index: bool = False):
    df.to_csv(C.TABLES / f"{name}.csv", index=index)


def kpi(section: str, name: str, value):
    """Print a KPI line (picked up by the dashboard) and persist it to reports/metrics.json."""
    print(f"[KPI] {name}: {value}")
    data = {}
    if METRICS_FILE.exists():
        try:
            data = json.loads(METRICS_FILE.read_text())
        except json.JSONDecodeError:
            data = {}
    data.setdefault(section, {})[name] = value if isinstance(value, (int, float, str, bool)) else str(value)
    METRICS_FILE.write_text(json.dumps(data, indent=2))
