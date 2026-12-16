# Uncertainty Tracks Age

Code for *When Uncertainty Tracks Age: Evaluating Prediction Intervals in Dental Radiographs and
Brain MRI* (IEEE Transactions on Medical Imaging, under review).

For fixed point predictions, the audit compares split-conformal intervals scaled by predicted age
with intervals that also use the part of a model's uncertainty that predicted age does not explain.

## Layout

```
panocnn/                library: models, training loop, data loading
panocnn/d2/analysis.py  interval procedure used by every analysis (frozen)
configs/                training recipes
experiments/findings/   hash locks checked by the registered runners
notebooks12/            simulation and gradient analysis (Section III, Fig. 2)
notebooks17/            dental CORAL and DEX heads, seed-42 outputs, BRAR inference
notebooks18/            brain MRI packing, training, analysis and ensembles
notebooks19/            dental seeds 1337 and 2718, main-fit analysis
notebooks21/            end-to-end Laplace heads
notebooks22/            dental refits with isolated calibration (Tables III and IV)
notebooks23/            beta-NLL brain head
analysis/               robustness checks, rotation, power, decomposition, older adults (Table V)
figures/                figure scripts
tests/
```

The notebook directories keep their original names because the frozen runners load one another by
path.

## Setup

```
pip install -e .          # Python 3.10+, PyTorch, NumPy < 2, SciPy
pytest tests
```

Training ran on Kaggle GPUs. Every analysis runs on a CPU and reads model outputs from `result/`.

## Order of work

1. Train the heads with the runners in `notebooks17` to `notebooks23`. Each writes predictions for
   the tune, calibration, test and external sets.
2. Run the registered analyses: `notebooks22/02_isolated_calibration_analysis.py` (dental),
   `notebooks18/03_d2_analysis.py` (brain), `notebooks21/02_f0090_analysis.py`,
   `notebooks23/02_f0092_analysis.py` and `notebooks18/04_d2_ensemble.py`.
3. Run the exploratory checks in `analysis/`, starting with `sensitivity.py` and
   `beta_sensitivity.py`.
4. Draw the figures with the scripts in `figures/`.

## Frozen files

Six files are frozen: `panocnn/d2/analysis.py` and the five registered analysis runners. Their
SHA-256 hashes are listed in `experiments/findings/`, and each runner stops if a hash does not
match. The hashes are computed after converting line endings to LF:

```
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" panocnn/d2/analysis.py
```

## Data

- OpenBHB is public. Pack the CAT12 grey-matter maps with `notebooks18/00_openbhb_pack.py`, then
  regenerate the participant split with
  `python -m panocnn.d2.split <pack>/metadata.csv configs/research/d2_assets/openbhb_split_seed42.csv`.
  The output must match the `sha256` in the accompanying `.meta.json`.
- BRAR v3 is public through its providers.
- The internal dental radiographs are restricted under ethics approval and cannot be shared.

The repository contains no images, model weights or per-image predictions.

## License

MIT
