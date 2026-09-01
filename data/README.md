# Data layout

Only `data/tabular/backdoor.npz` is included in this release.

Supported user-supplied files are:

- `data/tabular/backdoor.npz`: arrays `X` and `y`.
- `data/tabular/census.npz`: arrays `X` and `y`.
- `data/tabular/creditcard.csv`: feature columns and a binary `Class` column. `Time` and `Amount`, when present, receive the preprocessing used in the paper code.
- `data/tcga/data.h5`: datasets `RNASeq` and `label`. The retained TCGA task maps label `16` (Rectum Adenocarcinoma) to the minority class and all other labels to the majority class.

For NPZ files, `X` must be a two-dimensional numeric array and `y` a one-dimensional binary label array. To switch datasets, place the matching file at the path above and change the `--dataset` value in the README command.

