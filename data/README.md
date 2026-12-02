# Data Layout

`data/xtraffic/` contains the XTraffic sensor manifests for `Alameda`,
`Contra_Costa`, and `Orange`.

`data/demo_marula/` is a tiny sample for the smoke demo:

- `series.csv`
- `adjacency.csv`
- `metadata.json`

Prepared inputs follow `(time, node, feature)`, with feature 0 as the traffic
value. Adjacency matrices use the same node order as the value array.

Large raw datasets, checkpoints, and experiment outputs are not included.


