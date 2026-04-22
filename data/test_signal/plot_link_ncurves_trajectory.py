"""
N-Curves (cumulative arrival / departure) and queue-length plot for a single
signalized link in a DTALite scenario folder.

This version reconstructs CA(t) and CD(t) from **trajectory.csv** at
sub-minute resolution (default 1 s) so the cycle-by-cycle stop-go sawtooth
pattern at a signalized approach becomes visible.

Why trajectory.csv (and not td_link_performance.csv)?
-----------------------------------------------------
DTALite samples td_link_performance.csv in 1-minute bins by default
(`td_link_performance_sampling_interval_in_min` is an `int`, so you cannot
go sub-minute).  A typical signal cycle is ~100 s, so each 1-min bin mixes
red and green time -- the sawtooth averages out and the curves look smooth.

trajectory.csv instead records every vehicle's arrival time at every node
on its path to millisecond precision.  From those timestamps we can build
CA(t) and CD(t) at any resolution we want.

Convention for a link  u -> v  at a signalized approach
-------------------------------------------------------
    CA(t)  = # vehicles that have ARRIVED AT THE STOP BAR by time t
           = # vehicles whose (time at node u) + FFTT <= t
    CD(t)  = # vehicles that have DEPARTED the stop bar (= passed node v) by t
           = # vehicles whose (time at node v) <= t
    Q(t)   = CA(t) - CD(t)                     -- queue at the stop bar

FFTT (free-flow travel time on the link) is computed from link.csv as
    FFTT = length / free_speed
in whatever units settings.yml declares (default: miles / mph -> hours,
then converted to minutes).

Required inputs in the scenario folder
--------------------------------------
    trajectory.csv   -- produced when `simulation_output: 1` in settings.yml
    link.csv         -- for FFTT and signal phase shading
    settings.yml     -- for length_unit / speed_unit

Usage
-----
    cd data/test_signal
    python3 plot_link_ncurves.py                         # link 1->5, 1 s bins
    python3 plot_link_ncurves.py --from 3 --to 5
    python3 plot_link_ncurves.py --window 07:05 07:20    # zoom in
    python3 plot_link_ncurves.py --resolution-sec 2      # coarser, faster

Output
------
    ncurves_link_<from>_<to>.png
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

try:
    import yaml  # PyYAML
except ImportError:
    yaml = None


# ----------------------------------------------------------------------------
# Time parsing
# ----------------------------------------------------------------------------

# trajectory.csv stamps look like "0705:06.000" -> HH=07 MM=05 SS=06.000
TRAJ_TIME_RE = re.compile(r"^(\d{2})(\d{2}):(\d{2}(?:\.\d+)?)$")


def parse_traj_time_to_minute_of_day(stamp: str) -> float:
    """Parse 'HHMM:SS.sss' -> minute-of-day (float)."""
    m = TRAJ_TIME_RE.match(stamp.strip())
    if not m:
        raise ValueError(f"Unrecognized trajectory timestamp: {stamp!r}")
    hh, mm, ss = m.groups()
    return int(hh) * 60 + int(mm) + float(ss) / 60.0


def parse_hhmm(s: str) -> float:
    """Parse 'HH:MM' or 'HHMM' into minute-of-day."""
    s = s.strip().replace(":", "")
    if not s.isdigit() or len(s) not in (3, 4):
        raise ValueError(f"Expected HH:MM, got {s!r}")
    s = s.zfill(4)
    return int(s[:2]) * 60 + int(s[2:])


# ----------------------------------------------------------------------------
# Link / signal / unit metadata
# ----------------------------------------------------------------------------

def load_units(settings_yml: Path):
    """Return (length_unit, speed_unit). Defaults: mile / mph."""
    if yaml is None or not settings_yml.exists():
        return "mile", "mph"
    cfg = yaml.safe_load(settings_yml.read_text()) or {}
    u = cfg.get("unit", {}) or {}
    return (u.get("length_unit", "mile") or "mile").lower(), \
           (u.get("speed_unit", "mph") or "mph").lower()


def _to_miles(length: float, length_unit: str) -> float:
    if length_unit in ("mile", "miles", "mi"):
        return length
    if length_unit in ("km", "kilometer", "kilometers"):
        return length / 1.609344
    if length_unit in ("meter", "meters", "m"):
        return length / 1609.344
    raise ValueError(f"Unknown length_unit: {length_unit}")


def _to_mph(speed: float, speed_unit: str) -> float:
    if speed_unit in ("mph", "mi/h", "miles_per_hour"):
        return speed
    if speed_unit in ("kph", "km/h", "kmph"):
        return speed / 1.609344
    raise ValueError(f"Unknown speed_unit: {speed_unit}")


def load_link_meta(link_csv: Path, from_node: int, to_node: int,
                   length_unit: str, speed_unit: str):
    """Return dict with fftt_min and signal (cycle_sec, g0_sec, g1_sec)."""
    df = pd.read_csv(link_csv)
    row = df[(df["from_node_id"] == from_node) & (df["to_node_id"] == to_node)]
    if row.empty:
        raise ValueError(f"Link {from_node}->{to_node} not in {link_csv.name}")
    row = row.iloc[0]

    length_mi = _to_miles(float(row["length"]), length_unit)
    speed_mph = _to_mph(float(row["free_speed"]), speed_unit)
    fftt_min = (length_mi / speed_mph) * 60.0  # hours -> minutes

    cycle = row.get("cycle_length")
    g0 = row.get("start_green_time")
    g1 = row.get("end_green_time")
    if pd.isna(cycle) or pd.isna(g0) or pd.isna(g1):
        cycle_sec = g0_sec = g1_sec = None
    else:
        cycle_sec, g0_sec, g1_sec = float(cycle), float(g0), float(g1)

    return {
        "fftt_min": fftt_min,
        "cycle_sec": cycle_sec,
        "g0_sec": g0_sec,
        "g1_sec": g1_sec,
        "length_mi": length_mi,
        "speed_mph": speed_mph,
    }


# ----------------------------------------------------------------------------
# Trajectory -> per-vehicle arrivals / departures for one link
# ----------------------------------------------------------------------------

def load_link_events_from_trajectory(traj_csv: Path,
                                     from_node: int,
                                     to_node: int,
                                     fftt_min: float):
    """
    For every agent whose path contains the edge from_node -> to_node as two
    consecutive nodes, extract:
        entry_at_upstream_min  = time at node from_node (min-of-day)
        exit_at_downstream_min = time at node to_node   (min-of-day)
    Then:
        arrival_at_stopbar_min = entry + FFTT    (what CA(t) counts)
        departure_min          = exit            (what CD(t) counts)

    Returns (arrivals_sorted, departures_sorted) as np.ndarray[float, min].
    """
    df = pd.read_csv(traj_csv)
    need = {"node_sequence", "time_sequence"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{traj_csv.name} is missing columns: {missing}")

    arrivals, departures = [], []

    # trajectory sequences are ";"-delimited and end with a trailing ";"
    for node_seq, time_seq in zip(df["node_sequence"].astype(str),
                                  df["time_sequence"].astype(str)):
        nodes = [n for n in node_seq.split(";") if n]
        times = [t for t in time_seq.split(";") if t]
        if len(nodes) != len(times) or len(nodes) < 2:
            continue
        try:
            nodes_int = [int(n) for n in nodes]
        except ValueError:
            continue

        # scan every consecutive pair; the same link could in principle appear
        # more than once in a path (rare, but cheap to handle)
        for i in range(len(nodes_int) - 1):
            if nodes_int[i] == from_node and nodes_int[i + 1] == to_node:
                try:
                    t_in = parse_traj_time_to_minute_of_day(times[i])
                    t_out = parse_traj_time_to_minute_of_day(times[i + 1])
                except ValueError:
                    break
                # Skip vehicles that never finished the link.  DTALite writes
                # a sentinel (typically just before simulation start) into the
                # time at the downstream node when the vehicle was still on
                # the link when simulation ended.  Detectable by t_out < t_in
                # or t_out < arrival-at-stop-bar.
                if t_out < t_in + fftt_min - 1e-6:
                    break
                arrivals.append(t_in + fftt_min)
                departures.append(t_out)
                break  # one match per agent is enough

    if not arrivals:
        raise ValueError(
            f"No trajectories traversed link {from_node}->{to_node}. "
            f"Distinct node_sequences in the file include: "
            f"{sorted(set(df['node_sequence'].astype(str)))[:5]}..."
        )

    arrivals = np.sort(np.asarray(arrivals, dtype=float))
    departures = np.sort(np.asarray(departures, dtype=float))
    return arrivals, departures


# ----------------------------------------------------------------------------
# N-curve construction at arbitrary resolution
# ----------------------------------------------------------------------------

def build_ncurves(arrivals_min: np.ndarray,
                  departures_min: np.ndarray,
                  t_start_min: float,
                  t_end_min: float,
                  resolution_sec: float = 1.0):
    """
    Build CA(t), CD(t), Q(t) at uniform `resolution_sec` between
    [t_start_min, t_end_min].  Returns (t_min, CA, CD, Q).

    CA(t) = count(arrivals <= t);  CD(t) = count(departures <= t).
    """
    step_min = resolution_sec / 60.0
    n = int(np.ceil((t_end_min - t_start_min) / step_min)) + 1
    t_min = t_start_min + np.arange(n) * step_min
    CA = np.searchsorted(arrivals_min, t_min, side="right").astype(float)
    CD = np.searchsorted(departures_min, t_min, side="right").astype(float)
    Q = CA - CD
    return t_min, CA, CD, Q


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def _phase_strip(ax, t_start_rel, t_end_rel, cycle_min, g0_min, g1_min,
                 y_bottom, height):
    """Draw green/red bars of the signal cycle across [t_start_rel, t_end_rel]."""
    if cycle_min is None:
        return
    k = 0
    # Find the earliest cycle index whose right edge reaches t_start_rel.
    # Since cycles start at 0 (mod cycle_min), the first cycle we need is
    # floor(t_start_rel / cycle_min).
    k0 = int(np.floor(t_start_rel / cycle_min))
    k = k0
    while k * cycle_min <= t_end_rel:
        start = k * cycle_min
        # red 1: [start, start+g0)
        if g0_min > 0:
            ax.add_patch(Rectangle(
                (start, y_bottom), g0_min, height,
                facecolor="#c96a6a", edgecolor="none", alpha=0.85, zorder=3,
            ))
        # green: [start+g0, start+g1)
        ax.add_patch(Rectangle(
            (start + g0_min, y_bottom), g1_min - g0_min, height,
            facecolor="#6b8e4e", edgecolor="none", alpha=0.85, zorder=3,
        ))
        # red 2: [start+g1, start+cycle)
        if cycle_min - g1_min > 0:
            ax.add_patch(Rectangle(
                (start + g1_min, y_bottom), cycle_min - g1_min, height,
                facecolor="#c96a6a", edgecolor="none", alpha=0.85, zorder=3,
            ))
        k += 1


def plot_ncurves(t_min, CA, CD, Q,
                 cycle_sec, g0_sec, g1_sec,
                 out_path: Path,
                 from_node: int, to_node: int,
                 start_clock_min: float,
                 resolution_sec: float) -> None:
    t_rel = t_min - start_clock_min  # minutes since window start

    cycle_min = (cycle_sec / 60.0) if cycle_sec is not None else None
    g0_min = (g0_sec / 60.0) if g0_sec is not None else None
    g1_min = (g1_sec / 60.0) if g1_sec is not None else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    hh = int(start_clock_min // 60)
    mm = int(start_clock_min % 60)
    fig.suptitle(
        f"N-Curves from DTALite trajectories \u2014 Link {from_node}\u2192{to_node} "
        f"(clock starts {hh:02d}:{mm:02d}, \u0394t = {resolution_sec:g} s)",
        fontsize=14, fontweight="bold", color="#234a7d",
    )

    # -------- left panel: CA / CD --------
    ax1.set_title("N-Curves per Link", fontsize=13, fontweight="bold")
    ax1.fill_between(t_rel, CD, CA, color="#d97a7a", alpha=0.22,
                     label="Queue (CA \u2212 CD)", zorder=2)
    # step-style draw makes the cycle-by-cycle sawtooth visible
    ax1.plot(t_rel, CA, color="#1f3b66", linewidth=1.8, drawstyle="steps-post",
             label="Cumulative Arrival CA(t)", zorder=4)
    ax1.plot(t_rel, CD, color="#c71f1f", linewidth=1.8, drawstyle="steps-post",
             label="Cumulative Departure CD(t)", zorder=4)

    ymax = max(float(CA.max()) * 1.05, 10.0)
    strip_h = ymax * 0.03
    ax1.set_ylim(-strip_h * 1.6, ymax)
    _phase_strip(ax1, float(t_rel[0]), float(t_rel[-1]),
                 cycle_min, g0_min, g1_min, -strip_h * 1.4, strip_h)
    ax1.set_xlabel(f"Time (minutes after {hh:02d}:{mm:02d})")
    ax1.set_ylabel("Cumulative vehicles (veh)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9)

    # Annotate the gap at the midpoint -- it IS the queue.
    mid = len(t_rel) // 2
    if ymax > 1 and CA[mid] > 0:
        ax1.annotate(
            "Vertical gap = queue length\n(CA step rate > CD step rate = queue builds)",
            xy=(t_rel[mid], 0.5 * (CA[mid] + CD[mid])),
            xytext=(t_rel[max(mid - 1, 0)] - max(cycle_min or 1, 2),
                    0.5 * (CA[mid] + CD[mid]) + ymax * 0.10),
            fontsize=8.5, color="#a82222",
            arrowprops=dict(arrowstyle="->", color="#a82222", lw=0.9),
        )

    # -------- right panel: queue length --------
    ax2.set_title("Queue Length Over Time (from trajectories)",
                  fontsize=13, fontweight="bold")
    ax2.fill_between(t_rel, 0, Q, color="#e89b55", alpha=0.25, step="post", zorder=2)
    ax2.plot(t_rel, Q, color="#e07a2b", linewidth=1.8, drawstyle="steps-post",
             label="Queue length Q(t)", zorder=4)

    qmax = max(float(Q.max()) * 1.15, 5.0)
    strip_h2 = qmax * 0.03
    ax2.set_ylim(-strip_h2 * 1.6, qmax)
    _phase_strip(ax2, float(t_rel[0]), float(t_rel[-1]),
                 cycle_min, g0_min, g1_min, -strip_h2 * 1.4, strip_h2)
    ax2.set_xlabel(f"Time (minutes after {hh:02d}:{mm:02d})")
    ax2.set_ylabel("Vehicles in queue")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=9)

    peak_idx = int(np.argmax(Q))
    if Q[peak_idx] > 0:
        ax2.annotate(
            f"Peak queue = {Q[peak_idx]:.0f} veh",
            xy=(t_rel[peak_idx], Q[peak_idx]),
            xytext=(t_rel[peak_idx] - max(cycle_min or 1, 3),
                    Q[peak_idx] + qmax * 0.02),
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
                   help="Scenario folder with trajectory.csv and link.csv")
    p.add_argument("--from", dest="from_node", type=int, default=1,
                   help="Upstream node id of the link to plot")
    p.add_argument("--to", dest="to_node", type=int, default=5,
                   help="Downstream node id of the link to plot")
    p.add_argument("--window", nargs=2, metavar=("HH:MM", "HH:MM"), default=None,
                   help="Clock-time window to plot (inclusive start, exclusive end). "
                        "Default: from first arrival to last departure.")
    p.add_argument("--resolution-sec", type=float, default=1.0,
                   help="N-curve sampling resolution in seconds (default 1).")
    args = p.parse_args()

    scen = Path(args.scenario).resolve()
    traj_csv = scen / "trajectory.csv"
    link_csv = scen / "link.csv"
    settings_yml = scen / "settings.yml"

    if not traj_csv.exists():
        sys.stderr.write(
            f"[ERROR] {traj_csv} not found. Set `simulation_output: 1` in "
            f"settings.yml and rerun ./DTALite to produce it.\n"
        )
        return 2
    if not link_csv.exists():
        sys.stderr.write(f"[ERROR] {link_csv} not found.\n")
        return 2

    length_unit, speed_unit = load_units(settings_yml)
    meta = load_link_meta(link_csv, args.from_node, args.to_node,
                          length_unit, speed_unit)

    arrivals, departures = load_link_events_from_trajectory(
        traj_csv, args.from_node, args.to_node, meta["fftt_min"]
    )

    if args.window:
        t_start = parse_hhmm(args.window[0])
        t_end = parse_hhmm(args.window[1])
    else:
        # Pad a little so the first/last steps are visible.
        t_start = float(np.floor(arrivals[0] - 0.5))
        t_end = float(np.ceil(departures[-1] + 0.5))

    t_min, CA, CD, Q = build_ncurves(arrivals, departures,
                                     t_start, t_end, args.resolution_sec)

    # Summary
    print(
        f"Link {args.from_node}->{args.to_node}: "
        f"length={meta['length_mi']:g} mi, free_speed={meta['speed_mph']:g} mph, "
        f"FFTT={meta['fftt_min']:.2f} min.\n"
        f"Trajectories: {len(arrivals)} vehicles crossed this link.\n"
        f"Window: {int(t_start)//60:02d}:{int(t_start)%60:02d} "
        f"- {int(t_end)//60:02d}:{int(t_end)%60:02d} "
        f"({len(t_min)} samples @ {args.resolution_sec:g} s).\n"
        f"End-of-window CA = {CA[-1]:.0f}, CD = {CD[-1]:.0f}, "
        f"peak queue = {Q.max():.0f} veh."
    )
    if meta["cycle_sec"] is not None:
        print(
            f"Signal: cycle={meta['cycle_sec']:g}s, "
            f"green=[{meta['g0_sec']:g},{meta['g1_sec']:g}]s "
            f"(phase strip overlay enabled)."
        )
    else:
        print("No signal timing on this link; phase strip skipped.")

    out = scen / f"ncurves_link_{args.from_node}_{args.to_node}_trajectory.png"
    plot_ncurves(t_min, CA, CD, Q,
                 meta["cycle_sec"], meta["g0_sec"], meta["g1_sec"],
                 out, args.from_node, args.to_node, t_start, args.resolution_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
