# Project status and legacy notes

This page preserves material implementation, reproducibility, provenance, and security details from the earlier README while allowing the project overview to focus on the analytical workflow.

## Data and model interpretation

The historical snapshot contains multiple GTFS feed folders, a 2020 census-block population input, an acute-care-hospital spreadsheet, and a shopping-center GPX file. Feed versions, service periods, and redistribution permissions are not fully documented.

The final `training.py` model uses:

```python
X = data[["PopulationSum", "stopTimeSum"]]
y = data["busStopCount"]
```

`stopTimeSum` is the count of scheduled GTFS stop-time records associated with existing stops. It is not passenger demand, observed boardings, or evidence of the effect of adding a stop. Hospital, shopping-center, pickup, and drop-off columns are constructed but are not predictors in that final block.

The 10,044 locations in the clustered-stop export and 9,475 stop assignments in the cell export describe different artifacts. The cell table does not establish complete coverage of all exported stops, all transit operators, or all service periods.

## Evaluation limitations

- The experiment uses a random 70/30 split. Nearby cells may share spatial structure; geographic holdouts or spatial cross-validation are needed to evaluate generalization across locations.
- The legacy code wraps test predictions in a newly indexed pandas Series before subtracting them from `y_test`. This can misalign residuals. Regenerate the residuals with index alignment checked before interpreting them.
- `model_errors_*.csv` is produced from full-feature-table predictions, including training cells, and keeps only cells with `ActualBusStop > 0`. It is not a complete held-out residual set.
- Scheduled service is derived from the existing network and co-varies with the outcome. Its relationship with stop count does not establish unmet demand or a causal effect.
- Metric units, spatial boundary handling, feed service periods, source provenance, and repeatable evaluation still need explicit validation.

The README figures are aggregate descriptions of `hex_dataForTrain.csv`; they are not performance results. Their renderer uses no online basemap, loads no pickle, and trains no model. See [FIGURES.md](FIGURES.md).

## Original analysis and desktop setup

The original application has not been packaged into a fully pinned, portable environment. These commands show the existing entry points. Full legacy startup was not part of the recorded aggregate-figure check.

Use an expendable checkout for training because `training.py` overwrites CSV, Excel, and pickle artifacts in the working directory. Review input paths before execution.

```bash
python -m venv .venv-legacy
source .venv-legacy/bin/activate
python -m pip install pandas geopandas numpy matplotlib scikit-learn scipy \
  seaborn shapely gpxpy tqdm openpyxl PyQt5 PyQtWebEngine folium python-dotenv

python training.py
python main.py
```

The scripts and UI use root-relative paths. The plot page refers to `modeldata.xlsx`, while training writes `modelData.xlsx`; align these names on case-sensitive filesystems. Some comparison scripts also retain earlier machine/path assumptions.

`utils.py` reads `OPENROUTESERVICE_API_KEY` from the environment for optional routing integration. It is unnecessary for the figure-reproduction path. Use local credentials only for an integration you intend to run.

The recorded aggregate-renderer environment was Python 3.12.7, NumPy 1.26.4, and Matplotlib 3.11.2. Existing notes report that the generated PNGs were visually inspected. A changed input export requires updating its provenance before accepting replacement figures.

## Source rights and Git history

This documentation rewrite adds no source datasets, model weights, or personal records. Existing source files do not themselves grant redistribution rights; obtain or verify the relevant GTFS, census, and POI terms. No project-wide license has been assigned, and this documentation does not assign rights to pre-existing code or data.

Legacy Git LFS attributes apply to `*.txt`, `*.csv`, and `*.xlsx`, while some historical blobs are ordinary files. Git LFS may report that expected pointers are not pointers. This documentation does not migrate or rewrite those data files.

An `.env` file was tracked in an earlier public revision. It is absent from the current index and ignored going forward, but that does not remove it from public history. **Any credentials ever stored there should be rotated by their owner.** No secret values are reproduced here, and this documentation does not resolve historical exposure.
