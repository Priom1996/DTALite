"""
N-Curves (cumulative arrival / departure) and queue-length plot for a single
signalized link in a DTALite scenario folder.

This version reads DTALite's SIMULATION output directly.

Required inputs in the scenario folder
--------------------------------------
  td_link_performance.csv  -- produced when `simulation_output: 1` in
                              settings.yml (Step 8 of the DTALite pipeline).
                              Each row is one link in one time bin.
                              Columns used: from_node_id, to_node_id,
                                            time_period, CA, CD, queue.
  link.csv                 -- only for signal phase shading (cycle_length,
                              start_green_time, end_green_time).

No modelling happens in this script -- the N-curves are exactly CA(t) and
CD(t) as written by DTALite's mesoscopic simulation.

Usage
-----
    cd data/test_signal
    python3 plot_link_ncurves.py                   # link 1->5
    python3 plot_link_ncurves.py --from 3 --to 5   # any link in the file
    python3 plot_link_ncurves.py --window 07:00 07:30   # zoom to a time window

Output
------
    ncurves_link_<from>_<to>.png in the scenario folder.

If you need to re-run DTALite first, make sure settings.yml has
`simulation_output: 1` and then run `./DTALite` from the scenario folder.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------

TIME_RE = re.compile(r"^(\d{2})(\d{2}):(\d{2})\.(\d+)$")


def parse_bin_start_to_minute_of_day(time_period: str) -> float:
    """
    DTALite writes time bins as e.g. "0700:00.000_0701:00.000". Parse the
    left side and return minute-of-day (float, seconds included).
    """
    left = time_period.split("_")[0]
    m = TIME_RE.match(left)
    if not m:
        raise ValueError(f"Unrecognized time_period format: {time_period!r}")
    hh, mm, ss, frac = m.groups()
    return int(hh) * 60 + int(mm) + int(ss) / 60.0 + int(frac) / (60.0 * 10 ** len(frac))


def load_link_timeseries(td_csv: Path, from_node: int, to_node: int) -> pd.DataFrame:
    """Filter td_link_performance.csv to one link and add a minute-of-day column."""
    df = pd.read_csv(td_csv)
    mask = (df["from_node_id"] == from_node) & (df["to_node_id"] == to_node)
    if not mask.any():
        pairs = df[["from_node_id", "to_node_id"]].drop_duplicates().values.tolist()
        raise ValueError(
            f"Link {from_node}->{to_node} not in {td_csv.name}. Available: {pairs}"
        )
    sub = df.loc[mask, ["time_period", "CA", "CD", "queue"]].copy()
    sub["t_min"] = sub["time_period"].map(parse_bin_start_to_minute_of_day)
    sub = sub.sort_values("t_min").reset_index(drop=True)
    return sub


def load_signal_timing(link_csv: Path, from_node: int, to_node: int):
    """Return (cycle_sec, g0_sec, g1_sec) or (None, None, None) if unsignalized."""
    df = pd.read_csv(link_csv)
    row = df[(df["from_node_id"] == from_node) & (df["to_node_id"] == to_node)]
    if row.empty:
        return None, None, None
    row = row.iloc[0]
    if pd.isna(row.get("cycle_length")) or pd.isna(row.get("start_green_time")):
        return None, None, None
    return float(row["cycle_length"]), float(row["start_green_time"]), float(row["end_green_time"])


def parse_hhmm(s: str) -> float:
    """Parse 'HH:MM' or 'HHMM' into minute-of-day."""
    s = s.strip().replace(":", "")
    if not s.isdigit() or len(s) not in (3, 4):
        raise ValueError(f"Expected HH:MM, got {s!r}")
    s = s.zfill(4)
    return int(s[:2]) * 60 + int(s[2:])


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def _phase_strip(ax, t_min_rel, cycle_min, g0_min, g1_min, y_bottom, height):
    if cycle_min is None:
        return
    t_max = float(t_min_rel[-1])
    k = 0
    while k * cycle_min < t_max:
        start = k * cycle_min
        ax.add_patch(Rectangle(
            (start + g0_min, y_bottom), g1_min - g0_min, height,
            facecolor="#6b8e4e", edgecolor="none", alpha=0.85, zorder=3,
        ))
        ax.add_patch(Rectangle(
            (start, y_bottom), g0_min, height,
            facecolor="#c96a6a", edgecolor="none", alpha=0.85, zorder=3,
        ))
        ax.add_patch(Rectangle(
            (start + g1_min, y_bottom), cycle_min - g1_min, height,
            facecolor="#c96a6a", edgecolor="none", alpha=0.85, zorder=3,
        ))
        k += 1


def plot_ncurves(df: pd.DataFrame,
                 cycle_sec, g0_sec, g1_sec,
                 out_path: Path,
                 from_node: int, to_node: int,
                 start_clock_min: float) -> None:
    t_rel = df["t_min"].to_numpy() - start_clock_min   # minutes since window start
    CA = df["CA"].to_numpy()
    CD = df["CD"].to_numpy()
    Q = df["queue"].to_numpy()

    # Note: use `is not None` rather than truthiness -- start_green_time can
    # legitimately be 0 (first slot of the cycle is green), and `if 0.0` is False.
    cycle_min = (cycle_sec / 60.0) if cycle_sec is not None else None
    g0_min = (g0_sec / 60.0) if g0_sec is not None else None
    g1_min = (g1_sec / 60.0) if g1_sec is not None else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    hh = int(start_clock_min // 60)
    mm = int(start_clock_min % 60)
    fig.suptitle(
        f"N-Curves from DTALite simulation \u2014 Link {from_node}\u2192{to_node} "
        f"(clock starts at {hh:02d}:{mm:02d})",
        fontsize=14, fontweight="bold", color="#234a7d",
    )

    # -------- left panel: CA / CD --------
    ax1.set_title("N-Curves per Link", fontsize=13, fontweight="bold")
    ax1.fill_between(t_rel, CD, CA, color="#d97a7a", alpha=0.25,
                     label="Queue (CA \u2212 CD)", zorder=2)
    ax1.plot(t_rel, CA, color="#1f3b66", linewidth=2.2,
             label="Cumulative Arrival CA(t)", zorder=4)
    ax1.plot(t_rel, CD, color="#c71f1f", linewidth=2.2,
             label="Cumulative Departure CD(t)", zorder=4)

    ymax = max(CA.max() * 1.05, 10)
    strip_h = ymax * 0.03
    ax1.set_ylim(-strip_h * 1.6, ymax)
    _phase_strip(ax1, t_rel, cycle_min, g0_min, g1_min, -strip_h * 1.4, strip_h)
    ax1.set_xlabel(f"Time (minutes after {hh:02d}:{mm:02d})")
    ax1.set_ylabel("Cumulative vehicles (veh)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9)

    # Annotate the gap at the midpoint -- it IS the queue.
    mid = len(t_rel) // 2
    ax1.annotate(
        "Vertical gap = queue length\n(CA slope > CD slope = oversaturation)",
        xy=(t_rel[mid], 0.5 * (CA[mid] + CD[mid])),
        xytext=(t_rel[max(mid - 1, 0)] - max(cycle_min or 1, 2),
                0.5 * (CA[mid] + CD[mid]) + ymax * 0.10),
        fontsize=8.5, color="#a82222",
        arrowprops=dict(arrowstyle="->", color="#a82222", lw=0.9),
    )

    # -------- right panel: queue length --------
    ax2.set_title("Queue Length Over Time (from simulation)", fontsize=13, fontweight="bold")
    ax2.fill_between(t_rel, 0, Q, color="#e89b55", alpha=0.25, zorder=2)
    ax2.plot(t_rel, Q, color="#e07a2b", linewidth=2.2,
             label="Queue length Q(t)", zorder=4)

    qmax = max(Q.max() * 1.15, 5)
    strip_h2 = qmax * 0.03
    ax2.set_ylim(-strip_h2 * 1.6, qmax)
    _phase_strip(ax2, t_rel, cycle_min, g0_min, g1_min, -strip_h2 * 1.4, strip_h2)
    ax2.set_xlabel(f"Time (minutes after {hh:02d}:{mm:02d})")
    ax2.set_ylabel("Vehicles in queue")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=9)

    peak_idx = int(np.argmax(Q))
    ax2.annotate(
        f"Peak queue = {Q[peak_idx]:.0f} veh",
        xy=(t_rel[peak_idx], Q[peak_idx]),
        xytext=(t_rel[peak_idx] - max(cycle_min or 1, 3), Q[peak_idx] + qmax * 0.02),
        fontsize=8.5, color="#a82222",
        arrowprops=dict(arrowstyle="->", color="#a82222", lw=0.9),
    )

    if cycle_min is not None:
        legend_handles = [
            Rectangle((0, 0), 1, 1, facecolor="#6b8e4e", label="Green phase"),
            Rectangle((0, 0), 1, 1, facecolor="#c96a6a", label="Red phase"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=9,
                   bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"[OK] Wrote {out_path}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default=".",
                   help="Scenario folder containing td_link_performance.csv and link.csv")
    p.add_argument("--from", dest="from_node", type=int, default=1,
                   help="Upstream node id of the link to plot")
    p.add_argument("--to", dest="to_node", type=int, default=5,
                   help="Downstream node id of the link to plot")
    p.add_argument("--window", nargs=2, metavar=("HH:MM", "HH:MM"), default=None,
                   help="Clock-time window (inclusive start, exclusive end) to plot. "
                        "Default: the full range present in the file.")
    args = p.parse_args()

    scen = Path(args.scenario).resolve()
    td_csv = scen / "td_link_performance.csv"
    link_csv = scen / "link.csv"
    if not td_csv.exists():
        sys.stderr.write(
            f"[ERROR] {td_csv} not found. Set `simulation_output: 1` in settings.yml "
            f"and rerun ./DTALite to generate it.\n"
        )
        return 2
    if not link_csv.exists():
        sys.stderr.write(f"[ERROR] {link_csv} not found.\n")
        return 2

    df = load_link_timeseries(td_csv, args.from_node, args.to_node)
    cycle_sec, g0_sec, g1_sec = load_signal_timing(link_csv, args.from_node, args.to_node)

    if args.window:
        wstart = parse_hhmm(args.window[0])
        wend = parse_hhmm(args.window[1])
        df = df[(df["t_min"] >= wstart) & (df["t_min"] < wend)].reset_index(drop=True)
        if df.empty:
            sys.stderr.write(f"[ERROR] No rows in {args.window[0]}..{args.window[1]}\n")
            return 3
        start_clock_min = float(wstart)
    else:
        start_clock_min = float(df["t_min"].iloc[0])

    # Summary
    CA_end, CD_end = df["CA"].iloc[-1], df["CD"].iloc[-1]
    Qmax = df["queue"].max()
    print(
        f"Link {args.from_node}->{args.to_node}: "
        f"{len(df)} time bins, clock start minute-of-day = {start_clock_min:g}.\n"
        f"End-of-window CA = {CA_end:.0f} veh, CD = {CD_end:.0f} veh, "
        f"peak queue = {Qmax:.0f} veh."
    )
    if cycle_sec:
        print(
            f"Signal: cycle={cycle_sec:g}s, green=[{g0_sec:g},{g1_sec:g}]s "
            f"(phase strip overlay enabled)."
        )
    else:
        print("No signal timing on this link; phase strip skipped.")

    out = scen / f"ncurves_link_{args.from_node}_{args.to_node}_td.png"
    plot_ncurves(df, cycle_sec, g0_sec, g1_sec, out,
                 args.from_node, args.to_node, start_clock_min)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
