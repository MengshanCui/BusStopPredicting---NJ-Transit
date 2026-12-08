# NJ Transit · Spatial Bus-Stop Supply Modeling

A geospatial machine-learning prototype for exploring how existing bus-stop supply relates to population and scheduled service. The project combines GTFS feeds, census-block population and points of interest, aggregates them into analysis cells, compares regression models, and exposes maps and diagnostics in a PyQt desktop application.

**The modeled outcome is the number of clustered bus stops in a cell.** Passenger ridership, future demand and an optimal network design are outside the demonstrated scope.

![Historical aggregate analysis-cell maps](docs/figures/spatial-summary.png)

## What is implemented

- **GTFS preparation:** read stops and stop-time records from multiple feed folders; consolidate parent/child stations and duplicate locations.
- **Spatial processing:** use a projected coordinate system, merge nearby locations with DBSCAN at a 100 m threshold, and join population and points of interest to a hexagonal analysis grid.
- **Regression experiments:** fit Ridge, Lasso, support-vector regression and a random forest; explore grid resolutions and selected forest settings.
- **Desktop exploration:** display Folium-based maps and Matplotlib diagnostics through PyQt5.

The contribution is data preparation, spatial feature construction, comparative experiment scripts and desktop integration. The regressors, clustering algorithm and GIS libraries are established third-party methods.

## Data and modeling scope

The legacy repository snapshot contains 13 `stops.txt` feed files, a 2020 census-block population input, an acute-care-hospital spreadsheet, and a shopping-center GPX file. These inputs are historical project artifacts; feed versions, service dates and redistribution permissions are not fully documented here.

The bundled exports contain:

- **10,044** clustered locations in `effectiveBusStop.csv`;
- **9,717** analysis cells in `hex_dataForTrain.csv`;
- **9,475** clustered-stop assignments in that cell table; **2,264** cells have at least one assignment.

These tables have different scopes. The cell export does not establish that every location in the separate clustered-stop table is represented, or that all NJ transit operators and service periods are covered.

![Distribution of population and observed stop supply in the exported cells](docs/figures/coverage-profile.png)

The current `training.py` uses only these two predictors:

```python
X = data[["PopulationSum", "stopTimeSum"]]
y = data["busStopCount"]
```

`PopulationSum` is population aggregated into a cell. `stopTimeSum` is a count of scheduled GTFS stop-time records associated with existing stops. It is not a count of passenger boardings. Hospital, shopping-center and other columns are constructed but are not predictors in this final training block.

![Observed associations between the two predictors and bus-stop count](docs/figures/feature-associations.png)

All three figures above are newly rendered **aggregate descriptions of the bundled cell export**, not model-performance results. They use no online basemap, API, credentials or individual-level records. Their source revision, checksums, transformations and scope are recorded in [the figure notes](docs/FIGURES.md).

## Repository guide

```text
training.py             GTFS/GIS preparation and four-regressor experiment
loopTraining.py         Grid-resolution comparison script
randomFcomparison.py    Random-forest configuration comparison
main.py                 Desktop application entry point
main_window.py          Navigation between map, plots and settings
pages/                  PyQt map, plotting and file-selection views
BusStop/                Legacy GTFS feed folders
population/             Legacy census-block input
hospital/               Legacy hospital input
shoppingMall/           Legacy GPX input
docs/generate_figures.py Offline, read-only aggregate figure renderer
docs/figures/           README figures and aggregate provenance summary
```

## Reproduce the README figures

This is the verified lightweight path: it reads the existing CSV and does not fit models, load pickle files, download data or start the desktop UI.

```bash
python3.12 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r docs/requirements-figures.in
python -B docs/generate_figures.py
```

The renderer checks the input CSV checksum and required numeric fields before plotting. It was run with Python 3.12.7, NumPy 1.26.4 and Matplotlib 3.11.2. The resulting PNGs were visually inspected. A changed data export requires an explicit update of its provenance; no historical metric is silently reused.

## Run the legacy analysis or desktop application

The original application has not been packaged into a fully pinned, portable environment. These commands are an outline for a separately isolated environment, not a claim that the full application was rerun during this documentation update:

```bash
python -m pip install pandas geopandas numpy matplotlib scikit-learn scipy \
  seaborn shapely gpxpy tqdm openpyxl PyQt5 PyQtWebEngine folium python-dotenv

# From the repository root, after checking the local input paths:
python training.py
python main.py
```

`training.py` fits models and overwrites legacy CSV, Excel and pickle artifacts in the working directory. Run it only in an expendable checkout after reviewing inputs. The scripts and UI rely on root-relative paths; the plot page also refers to `modeldata.xlsx`, while training writes `modelData.xlsx`, which matters on case-sensitive filesystems. Old pickles are neither required nor loaded by the README figure renderer.

`utils.py` looks up `OPENROUTESERVICE_API_KEY` from the environment for optional routing integrations. Supply your own credentials locally only if using that integration; none are needed for the figures. Do not commit `.env` or real credentials.

## Validation limits and next work

- The experiment uses a random 70/30 split. Nearby cells can share spatial structure; geographic holdouts or spatial cross-validation are needed before claiming spatial generalization.
- Scheduled service is derived from the existing network and co-varies with the target. Its association with stop supply does not show unmet passenger demand or the effect of adding a stop.
- The legacy training script converts test predictions to a fresh-indexed pandas Series before subtraction from `y_test`. This can misalign residuals by index. Residual exports and candidate-location maps should be regenerated with index alignment checked before interpretation.
- The legacy `model_errors_*.csv` export keeps only cells with `ActualBusStop > 0` and uses predictions from the full feature table, including training cells. It is not a complete held-out residual set. No R², accuracy improvement or optimal-stop recommendation is asserted by this README.
- Metric units, spatial boundary handling, feed service periods, data provenance and a repeatable evaluation suite still need explicit validation.

## Data, security and licensing

This documentation update adds only code, documentation and aggregate graphics; it does not add new source datasets, maps, model weights or personal data. Existing input files should not be treated as a license to redistribute their underlying sources. Obtain or verify the relevant GTFS, census and POI terms for your use. No project-wide license has been declared, so this README does not assign rights to pre-existing code or data.

The repository has legacy Git LFS attributes for `*.txt`, `*.csv` and `*.xlsx`, while some historical blobs are ordinary files. Git LFS may report that expected pointers are not pointers. This documentation change does not migrate or rewrite those data files.

An `.env` file was tracked in the earlier public revision. It is removed from the current index and ignored going forward; **that does not remove it from public history**. Any credentials ever stored there should be rotated by their owner. Publishing this update does not resolve historical exposure.
