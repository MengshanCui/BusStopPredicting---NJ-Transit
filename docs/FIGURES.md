# Figure sources and scope

These figures are offline aggregate views of the existing repository artifact
`hex_dataForTrain.csv` at source revision
`007467e7722fdab0e459d00e9b4d948ada23b9f9`.

Input SHA-256:
`4db62f732961571d951cf46d4f9c5b779c9f9c7fbd9831b742f39b8dc1c340c7`.

The export contains 9,717 numeric cell records, 9,475 assigned clustered stops,
and 2,264 cells with at least one assigned stop. The separate
`effectiveBusStop.csv` has 10,044 clustered locations; no equality of those
different export scopes is assumed.

## Individual figures

- **`spatial-summary.png`** plots cell centroids in longitude/latitude. The left
  panel shows clustered stop counts, with zero-stop cells in gray. The right
  panel shows population. Positive values use logarithmic color scales. No
  basemap tiles, geographic boundary dataset or raw stop markers are embedded.
- **`coverage-profile.png`** counts cells in explicit stop-count groups and
  shows a population histogram using logarithmically spaced bins. Counts are
  calculated directly from the full cell export; cells are not sampled.
- **`feature-associations.png`** uses two-dimensional histograms of each of the
  actual two training predictors against `busStopCount`. Both coordinate axes
  use `log(1+x)` and are labeled with original count values. Color is the number
  of cell records in a bin, using a logarithmic color scale.

The three PNGs are descriptive charts, not screenshots of a validated model
run. They contain no R² estimates, forecast or causal claim. In particular,
`stopTimeSum` comes from the existing scheduled network and is not passenger
ridership. Zero assigned stops in an analysis cell does not prove unmet demand.

## Reproduction and privacy

Run `python -B docs/generate_figures.py` from a Python environment with NumPy and
Matplotlib. The renderer verifies the input checksum and finite, nonnegative
count fields. It does not import the training application, load model pickles,
read `.env`, contact a service or access individual-level records.

Only aggregate PNGs and their provenance summary are added in this documentation
update. No additional raw input data are redistributed. The licenses and exact
versions of the legacy GTFS/census/POI artifacts have not been independently
verified; an existing public copy is not proof of redistribution permission.
Future public data examples should use a documented authorized snapshot or a
clearly labeled synthetic dataset.
