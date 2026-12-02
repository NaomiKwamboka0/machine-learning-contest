# Data

The competition files are not in this repo. They belong to the Hack4Hack Factory Doctor challenge and the rules do not allow sharing them.

Put these six files in this folder (or in the repo root, the code checks both):

- `train_vibration.npy` (20,000 x 2,048, float16, in g)
- `train_machines.csv` (one row per training machine, same order as the .npy, with `label`)
- `test_vibration.npy` (10,000 x 2,048)
- `test_machines.csv`
- `bearings.csv` (fault frequency orders for the 6 bearing models)
- `sample_submission.csv`

The loader opens the .npy files with `allow_pickle=False` and checks shapes, ids and values before anything runs on them.
