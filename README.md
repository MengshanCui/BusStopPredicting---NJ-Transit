# TransitLens

### Geospatial Bus-Stop Coverage Analysis

TransitLens brings bus-stop locations, scheduled service, census population, and local points of interest into a common spatial workflow. It consolidates nearby stops, aggregates the inputs into a hexagonal grid, compares models of existing stop supply, and presents the results through maps and a desktop analysis interface.

The project makes it possible to explore how the existing network is distributed relative to surrounding communities. Its engineering contribution spans the full analytical workflow: **GTFS preparation, geospatial feature construction, regression experiments, and interactive visual exploration**.

**Current scope:** a research prototype modeling the number of clustered bus stops in an analysis cell.

![Bus-stop supply and population across the exported analysis cells](docs/figures/spatial-summary.png)

*Historical aggregate data from the bundled analysis table. This figure describes the data rather than model accuracy.*

## Why this project

A map of bus stops shows where service is located, but it does not make heterogeneous transit, population, and place data directly comparable. TransitLens organizes those sources into shared geographic units so their relationships can be examined together.

The workflow supports questions such as how stop concentrations vary with population, how scheduled service relates to observed stop counts, and how changing the spatial grid affects a modeling experiment. Maps and plots provide a way to inspect these patterns alongside the tabular analysis.

## What the system does

| Stage | Implementation | Why it matters |
| --- | --- | --- |
| Prepare transit data | Read GTFS stop and stop-time records; consolidate station relationships and overlapping locations | Create a consistent starting point from multiple feeds |
| Align geographic sources | Project coordinates and cluster nearby stop locations using DBSCAN with a 100 m threshold | Reduce duplicate locations before spatial aggregation |
| Construct analysis cells | Join population, stop, hospital, and shopping-center records to a hexagonal grid | Make geographically different sources comparable |
| Compare models | Fit Ridge, Lasso, support-vector regression, and random forest; include separate grid-resolution and forest-setting experiments | Explore how representation and model choice affect the analysis |
| Inspect the results | Present maps, file-selection controls, coordinate navigation, and plots in a PyQt desktop application | Connect model development to visual inspection |

The final training block uses **population** (`PopulationSum`) and **scheduled stop-time records** (`stopTimeSum`) to model **clustered stop count** (`busStopCount`). Hospital and shopping-center features are constructed in the preparation workflow but are not included in that final two-feature model.

## Data at a glance

| Bundled artifact | Recorded scope |
| --- | --- |
| GTFS inputs | 13 `stops.txt` feed files |
| Clustered-location export | 10,044 locations in `effectiveBusStop.csv` |
| Analysis-cell export | 9,717 cells in `hex_dataForTrain.csv` |
| Cells containing assigned stops | 2,264 |
| Clustered-stop assignments in the cell export | 9,475 |

The location and cell exports have different scopes; their totals should not be treated as interchangeable. Figure provenance and input checksums are recorded in [the figure notes](docs/FIGURES.md) and [the aggregate summary](docs/figures/source-summary.json).

## Explore the project

Start with the existing maps and reproduce them from the bundled cell export:

```bash
python3.12 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r docs/requirements-figures.in
python -B docs/generate_figures.py
```

This lightweight path checks the input checksum and regenerates aggregate graphics. It does not train models or start the desktop application. The existing figure notes record a completed run with Python 3.12.7, NumPy 1.26.4, and Matplotlib 3.11.2.

For the original training and desktop scripts, see [setup and project status](docs/PROJECT_STATUS.md).

## Code map

| File | Purpose |
| --- | --- |
| [`training.py`](training.py) | GTFS/GIS preparation and the four-regressor experiment |
| [`loopTraining.py`](loopTraining.py) | Grid-resolution experiments |
| [`randomFcomparison.py`](randomFcomparison.py) | Random-forest configuration experiments |
| [`main.py`](main.py), [`main_window.py`](main_window.py) | Desktop entry point and navigation |
| [`pages/`](pages/) | Map, plot, and input-selection views |
| [`docs/generate_figures.py`](docs/generate_figures.py) | Reproducible aggregate figure generation |

**Stack:** Python · pandas · GeoPandas · Shapely · scikit-learn · PyQt5 · Folium · Matplotlib.

## Interpretation and next steps

The modeled outcome is **existing stop supply**. Scheduled GTFS events are not passenger counts, and model residuals alone cannot establish unmet demand or optimal locations for new stops.

The next validation steps are spatial holdouts, alignment-correct residual exports, clearer feed provenance, and a portable application environment. Current residual exports include training cells and omit zero-stop cells, so they should not be presented as held-out performance. No accuracy or deployment claim is made from those artifacts.

Detailed evaluation limits, legacy execution notes, and data-rights information are preserved in [project status](docs/PROJECT_STATUS.md). Any credentials previously committed in the historical `.env` file must be rotated by their owner; removing the current file does not remove Git history.
