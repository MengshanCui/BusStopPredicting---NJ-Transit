"""Render aggregate legacy cell exports; no training, network, raw inputs or pickle loading."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nj-transit-figures-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "hex_dataForTrain.csv"
OUT = ROOT / "docs" / "figures"
SOURCE_REVISION = "007467e7722fdab0e459d00e9b4d948ada23b9f9"
EXPECTED_SHA256 = "4db62f732961571d951cf46d4f9c5b779c9f9c7fbd9831b742f39b8dc1c340c7"
FIELDS = ("busStopCount", "PopulationSum", "stopTimeSum", "lon", "lat")
INK, MUTED, TEAL, ORANGE = "#132d42", "#536879", "#087f8c", "#dc794a"


def load_cells():
    digest = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Input export changed: review provenance before updating the expected checksum.")
    values = {key: [] for key in FIELDS}
    with INPUT.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Missing required numeric fields.")
        for row in reader:
            for key in FIELDS:
                values[key].append(float(row[key]))
    data = {key: np.asarray(vals, dtype=float) for key, vals in values.items()}
    if not data["lon"].size or not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError("Expected nonempty finite numeric cell records.")
    if any((data[key] < 0).any() for key in ("busStopCount", "PopulationSum", "stopTimeSum")):
        raise ValueError("Counts must be nonnegative.")
    if not np.equal(data["busStopCount"], np.floor(data["busStopCount"])).all():
        raise ValueError("Stop counts must be integral.")
    return data, digest


def base_figure(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    fig.patch.set_facecolor("#fafcfd")
    fig.subplots_adjust(left=0.08, right=0.94, bottom=0.24, top=0.73, wspace=0.36)
    fig.text(0.06, 0.94, "NJ TRANSIT  /  EXPLORATORY GIS + ML", color=TEAL, fontsize=11, weight="bold")
    fig.text(0.06, 0.875, title, fontsize=25, weight="bold", color=INK)
    fig.text(0.06, 0.825, subtitle, fontsize=12.5, color=MUTED)
    fig.text(0.06, 0.065, "Source: bundled hex_dataForTrain.csv · historical aggregate snapshot · no model-performance claim",
             fontsize=10.2, color=MUTED)
    for ax in axes:
        ax.set_facecolor("#fafcfd")
        ax.tick_params(labelsize=11, colors=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#becbd3")
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, facecolor=fig.get_facecolor(),
                metadata={"Software": "Matplotlib; docs/generate_figures.py"})
    plt.close(fig)


def spatial_summary(data):
    fig, axes = base_figure("A spatial view of the analysis cells", "9,717 exported cells; each marker is a cell centroid, without an online basemap.")
    lon, lat, stops, population = (data[k] for k in ("lon", "lat", "busStopCount", "PopulationSum"))
    layers = ((stops, "Clustered bus stops per cell", "YlGnBu", 1, 39),
              (population, "Population per cell", "magma_r", 1, float(population.max())))
    for ax, (values, title, cmap, vmin, vmax) in zip(axes, layers):
        ax.scatter(lon, lat, s=8, marker="h", c="#e1e8ec", linewidths=0)
        nonzero = values > 0
        dots = ax.scatter(lon[nonzero], lat[nonzero], c=values[nonzero], s=8, marker="h", linewidths=0,
                          cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), rasterized=True)
        ax.set_title(title, loc="left", fontsize=13.5, color=INK, pad=12, weight="bold")
        ax.set_xlabel("Longitude (degrees)", fontsize=12, color=INK)
        ax.set_ylabel("Latitude (degrees)", fontsize=12, color=INK)
        ax.set_aspect(1 / np.cos(np.deg2rad(np.median(lat))))
        cbar = fig.colorbar(dots, ax=ax, fraction=0.042, pad=0.025)
        cbar.ax.tick_params(labelsize=10, colors=MUTED)
        cbar.set_label("Count · logarithmic color scale", fontsize=10, color=MUTED)
    fig.text(0.08, 0.115, "Left: gray = zero assigned stops. Exported analysis extent, not an official service boundary.", fontsize=10.2, color=MUTED)
    save(fig, "spatial-summary.png")


def coverage_profile(data):
    stops, population = data["busStopCount"], data["PopulationSum"]
    fig, axes = base_figure("The exported supply is uneven", "Observed distributions in the historical cell table; no demand or service-quality inference.")
    labels = ["0", "1–2", "3–5", "6–10", "11–20", "21+"]
    masks = [stops == 0, (stops >= 1) & (stops <= 2), (stops >= 3) & (stops <= 5),
             (stops >= 6) & (stops <= 10), (stops >= 11) & (stops <= 20), stops >= 21]
    counts = np.asarray([mask.sum() for mask in masks])
    ax = axes[0]
    bars = ax.bar(labels, counts, color=["#9cafbc"] + [TEAL] * 5, width=0.67)
    ax.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=5, fontsize=11, color=INK)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_xlabel("Clustered stops assigned to a cell", fontsize=12, color=INK, labelpad=10)
    ax.set_ylabel("Number of analysis cells", fontsize=12, color=INK)
    ax.set_title("Stop-count distribution", loc="left", fontsize=13.5, color=INK, pad=12, weight="bold")
    ax.grid(axis="y", color="#e3eaf0")
    ax = axes[1]
    bins = np.geomspace(max(1, population.min()), population.max() * 1.001, 30)
    ax.hist(population, bins=bins, color=ORANGE, edgecolor="#fafcfd", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Population per cell · logarithmic axis", fontsize=12, color=INK, labelpad=10)
    ax.set_ylabel("Number of analysis cells", fontsize=12, color=INK)
    ax.set_title("Population distribution", loc="left", fontsize=13.5, color=INK, pad=12, weight="bold")
    ax.grid(axis="y", color="#e3eaf0")
    fig.text(0.08, 0.115, f"{(stops > 0).sum():,} cells have ≥1 assigned stop; {(stops == 0).sum():,} have zero. Zero alone does not imply unmet demand.", fontsize=10.2, color=MUTED)
    save(fig, "coverage-profile.png")


def feature_associations(data):
    fig, axes = base_figure("How the predictors relate to stop supply", "All 9,717 cells, binned. Color counts cells; no fitted model or held-out result is shown.")
    y = np.log1p(data["busStopCount"])
    for ax, key, title, ticks in zip(
        axes, ("PopulationSum", "stopTimeSum"),
        ("Population and stop supply", "Scheduled service and stop supply"),
        ([1, 10, 100, 1000, 10000], [0, 10, 100, 1000, 10000]),
    ):
        plot = ax.hist2d(np.log1p(data[key]), y, bins=(36, 24), norm=LogNorm(vmin=1), cmap="viridis", cmin=1)
        ax.set_title(title, loc="left", fontsize=13.5, color=INK, pad=12, weight="bold")
        ax.set_xticks(np.log1p(ticks), labels=[f"{tick:,}" for tick in ticks])
        yticks = [0, 1, 2, 5, 10, 20, 40]
        ax.set_yticks(np.log1p(yticks), labels=[str(tick) for tick in yticks])
        ax.set_ylabel("Clustered bus stops per cell · log1p", fontsize=12, color=INK)
        xlabel = "Population per cell · log1p" if key == "PopulationSum" else "Scheduled stop-time records · log1p"
        ax.set_xlabel(xlabel, fontsize=12, color=INK, labelpad=10)
        cbar = fig.colorbar(plot[3], ax=ax, fraction=0.042, pad=0.025)
        cbar.set_label("Analysis cells · log color", fontsize=10, color=MUTED)
        cbar.ax.tick_params(labelsize=10, colors=MUTED)
    fig.text(0.08, 0.115, "Scheduled service is derived from the existing stop network. Associations are descriptive, not causal.", fontsize=10.2, color=MUTED)
    save(fig, "feature-associations.png")


def main():
    data, digest = load_cells()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlepad": 10})
    spatial_summary(data)
    coverage_profile(data)
    feature_associations(data)
    summary = {
        "source_revision": SOURCE_REVISION,
        "source_file": "hex_dataForTrain.csv",
        "source_sha256": digest,
        "source_rows": len(data["busStopCount"]),
        "cells_with_assigned_stops": int((data["busStopCount"] > 0).sum()),
        "cells_without_assigned_stops": int((data["busStopCount"] == 0).sum()),
        "clustered_stop_assignments": int(data["busStopCount"].sum()),
        "maximum_stops_per_cell": int(data["busStopCount"].max()),
        "figures": ["spatial-summary.png", "coverage-profile.png", "feature-associations.png"],
        "scope": "Aggregate descriptions of a legacy export; no training or model evaluation.",
        "new_source_data_downloaded": False,
        "pickle_loaded": False,
        "online_basemap_used": False,
    }
    (OUT / "source-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
