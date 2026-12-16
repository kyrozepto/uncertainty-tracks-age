# Uncertainty Tracks Age

Code for *When Uncertainty Tracks Age: Evaluating Prediction Intervals in Dental Radiographs and
Brain MRI* (IEEE Transactions on Medical Imaging, under review).

For fixed point predictions, the audit compares split-conformal intervals scaled by predicted age
with intervals that also use the part of a model's uncertainty that predicted age does not explain.

## Layout

```
panocnn/                               library: models, training loop, data loading
panocnn/d2/analysis.py                 interval procedure used by every analysis (frozen)
configs/                               training recipes
protocols/                             hash locks checked by the registered analyses
experiments/
  width_simulation/                    simulation and gradient analysis (Section III, Fig. 2)
  dental_baselines/                    dental CORAL and DEX heads, seed-42 outputs, BRAR inference
  brain_mri/                           brain MRI packing, training, analysis and ensembles
  dental_seeds/                        dental seeds 1337 and 2718, main-fit analysis
  laplace_e2e/                         end-to-end Laplace heads
  dental_isolated_calibration/         dental refits with isolated calibration (Tables III and IV)
  brain_beta_nll/                      beta-NLL brain head
analysis/                              robustness checks, rotation, power, older adults
figures/                               figure scripts
tests/
```

## Paper to code

| Paper | Script | Reads from `result/` |
|---|---|---|
| Fig. 1 | `figures/make_fig1.py` | `nb17`, `tmi_figs` |
| Fig. 2 | `figures/make_fig2.py`, from `experiments/width_simulation/01_width_mechanism.py` | `nb12` |
| Fig. 3 | `figures/make_fig3.py` | `nb17`, `nb18` |
| Fig. 4 | `analysis/reporting_intervals.py`, then `figures/make_figs.py`, output `fig4_band_coverage_width` | `nb17`, `nb18`, `nb19` |
| Not in the paper | `figures/make_figs.py`, output `fig5_replication_referral` | `nb17`, `nb18`, `nb19`, `nb21`, `nb23` |
| Tables II to IV, dental refits | `experiments/dental_isolated_calibration/02_isolated_calibration_analysis.py`, `analysis/revision_checks.py` | `nb17`, `nb18`, `nb19`, `nb21`, `nb22` |
| Tables II to IV, brain heads | `experiments/brain_mri/03_d2_analysis.py`, `experiments/brain_beta_nll/02_f0092_analysis.py`, `analysis/sensitivity.py`, `analysis/rotation.py`, `analysis/beta_extras.py` | `nb18`, `nb21`, `nb23` |
| Confidence intervals in Table II, Fig. 4 and the 18-year analysis | `analysis/reporting_intervals.py` | `nb17`, `nb18`, `nb19`, `nb22`, `nb23` |
| Table IV, flexible age-only and age + uncertainty comparison | `analysis/flexible_audit.py`, with `--matched` for equal external coverage | `nb18`, `nb22`, `nb23` |
| Positive controls for that comparison | `analysis/flexible_audit.py --control` | none, simulated |
| Power and error rate of the rotated rule | `analysis/rotation_validation.py` | none, simulated |
| Fit of the width theory to the trained heads | `analysis/width_theory_check.py` | `nb18`, `nb22` |
| Older-adult coverage gaps, Section VI-C | `analysis/older_adults.py`, `analysis/older_adults_e2e.py` | `nb17`, `nb19`, `nb21` |

Folders in `result/` keep the numbers used during the study: `nb12` width simulation, `nb17` dental
baselines, `nb18` brain MRI, `nb19` dental seeds, `nb21` end-to-end Laplace, `nb22` isolated
calibration and `nb23` beta-NLL.

## Setup

```
pip install -e .          # Python 3.10+, PyTorch, NumPy < 2, SciPy
pytest tests
```

Training ran on Kaggle GPUs. Every analysis runs on a CPU and reads model outputs from `result/`.

To check an installation without any study data, run the tests and the simulated analyses:

```
python analysis/run_all.py --simulated
```

`python analysis/run_all.py` runs every analysis of saved predictions in order, and `--list` prints the
steps. The dental radiographs, ages and per-image dental predictions are restricted under the ethics
approval and are not distributed. The brain and BRAR parts can be rebuilt from public data.

## Order of work

1. Train the heads with the training scripts in `experiments/`. Each writes predictions for the
   tune, calibration, test and external sets.
2. Run the registered analyses from the repository root:
   - `experiments/dental_seeds/02_dental_seeds_analysis.py` (main dental fits)
   - `experiments/dental_isolated_calibration/02_isolated_calibration_analysis.py` (dental refits)
   - `experiments/brain_mri/03_d2_analysis.py` (brain)
   - `experiments/brain_mri/04_d2_ensemble.py` (brain ensembles)
   - `experiments/laplace_e2e/02_f0090_analysis.py` (end-to-end Laplace heads)
   - `experiments/brain_beta_nll/02_f0092_analysis.py` (beta-NLL brain head)
3. Run the exploratory checks in `analysis/`, starting with `sensitivity.py` and
   `beta_sensitivity.py`.
4. Draw the figures with the scripts in `figures/`.

The training scripts were written as Kaggle kernels and expect inputs under `/kaggle/input`. The
`push_*.py` launchers that some of them mention only uploaded those kernels and are not included.

## Frozen files

Six files are frozen: `panocnn/d2/analysis.py` and five registered analyses (all those in step 2
except `03_d2_analysis.py`, which checks only the hash of `panocnn/d2/analysis.py`). Their SHA-256
hashes are listed in `protocols/`, and each analysis stops if a hash does not match.

The analyses were frozen in folders named `notebooks18` to `notebooks23`. They were later moved to
`experiments/`, which changed the paths inside them and therefore their hashes. `protocols/` lists
both the original and the current hash. The original files are at the git tag `frozen-original`, and
`git diff -M frozen-original -- '*.py'` shows that only paths and usage text changed in them.
`panocnn/d2/analysis.py`, the interval procedure itself, is unchanged.

The hashes are computed after converting line endings to LF:

```
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" panocnn/d2/analysis.py
```

## Data

- OpenBHB is public. Pack the CAT12 grey-matter maps with
  `experiments/brain_mri/00_openbhb_pack.py`, then regenerate the participant split with
  `python -m panocnn.d2.split <pack>/metadata.csv configs/research/d2_assets/openbhb_split_seed42.csv`.
  The output must match the `sha256` in the accompanying `.meta.json`.
- BRAR v3 is public through its providers.
- The internal dental radiographs are restricted under ethics approval and cannot be shared.
  The person grouping derived from them (`patient_groups.csv`) is withheld too, so the isolated
  refits cannot be retrained without data access.

The repository contains no images, model weights or per-image predictions.

## License

MIT
