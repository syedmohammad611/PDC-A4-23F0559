"""Metrics engine for PDC Assignment 4 (Question 3, Part B)."""

import math
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "results" / "raw_timings.csv"
METRICS_CSV = ROOT_DIR / "results" / "metrics.csv"


def speedup(t_s: float, t_p: float) -> float:
    """Compute parallel speedup S = T_S / T_P."""
    return t_s / t_p


def efficiency(s: float, p: int) -> float:
    """Compute parallel efficiency E = S / p."""
    return s / p


def cost(p: int, t_p: float) -> float:
    """Compute parallel cost C = p * T_P."""
    return p * t_p


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    """Compute total parallel overhead T_o = p * T_P - T_S."""
    return p * t_p - t_s


def serial_fraction(s: float, p: int) -> float:
    """Compute Amdahl's experimentally determined serial fraction f."""
    if p <= 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


def compute_metrics(raw_path: Path = RAW_CSV, out_path: Path = METRICS_CSV) -> pd.DataFrame:
    raw = pd.read_csv(raw_path)
    medians = raw.groupby(["workload", "n", "p"])["time_sec"].median()
    rows = []
    parallel_series = medians.loc["parallel"]
    serial_series = medians.loc["serial"]
    for (n_val, p_val), t_p in parallel_series.items():
        t_s = float(serial_series.loc[(n_val, 1)])
        s_val = speedup(t_s, float(t_p))
        rows.append({
            "n": int(n_val),
            "p": int(p_val),
            "T_S": t_s,
            "T_P": float(t_p),
            "speedup": s_val,
            "efficiency": efficiency(s_val, int(p_val)),
            "cost": cost(int(p_val), float(t_p)),
            "overhead": total_overhead(int(p_val), float(t_p), t_s),
            "serial_fraction": serial_fraction(s_val, int(p_val)),
        })
    df = pd.DataFrame(rows).sort_values(["n", "p"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
