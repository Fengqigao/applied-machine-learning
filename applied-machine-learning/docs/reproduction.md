# Reproduction

Python 3.11 recommended. Install requirements and a compatible PyTorch/torchvision pair for your hardware. Run each notebook from its own experiment directory.

| Project | Dataset | Local fallback in experiment folder |
|---|---|---|
| 01 | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | `data/adult.data` |
| 02 | [UCI Student Dropout](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | `data/data.csv` (semicolon-delimited) |
| 03 | [UCI Obesity Levels](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) | `data/ObesityDataSet_raw_and_data_sinthetic.csv` |
| 04 | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | `data/oxford-iiit-pet.zip` |
| 05 | [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | `data/train-00000-of-00001.parquet`, `data/test-00000-of-00001.parquet` |

Loaders attempt downloads if the local files are absent. Pretrained weights download separately. No datasets or checkpoints are bundled.

## Evaluation notes

- **01:** Updated notebook ran all 25 code cells in order without saved errors; 32,561 rows loaded, 4,262 missing entries identified; explicit Unknown imputation restored the expected category shares. Both models use the same stratified split (6,145 test records), with training-only encoding. Scores are exploratory associations, not causal or adverse-decision models.
- **02:** Training-only preprocessing, three-fold CV and stratified holdout. Solver time comparisons use differing iteration budgets; dropout recall remains limited.
- **03:** Stratified train/validation/test; select by validation macro-F1. Removing Height and Weight reduced macro-F1 to 73.69%, showing reliance on target-related features. No clinical-validation claim.
- **04:** Official test split; four executed CNN configurations, no progressive/full extension results. CUDA is required by default; use `ALLOW_CPU=True` for intentional CPU runs. `RUN_EXTRA_TUNING=False` by default.
- **05:** Official 7,600-document test set; seven training configurations. Keep `INCLUDE_FULL_REFERENCE=True`; `REUSE_COMPLETED=False` retrains. Timing excludes validation/checkpoint saving and inference excludes preprocessing/transfer. LoRA adapter size excludes the shared base.

## Verification

```bash
python tests/check_notebooks.py
python tests/verify_classical.py
```

All notebook cells passed syntax checks. Lab 1 synthetic end-to-end smoke test and Lab 2 gradient, 12 solver/penalty, and multiclass tests passed in the earlier verification environment. The updated Lab 1 real-data outputs were checked directly against the supplied notebook; its code matches the previously checked version. Lab 2–5 metrics and figures are retained historical outputs, not newly trained results. Full training and dependency installation were not repeated here.

The CSV includes recorded metrics; empty fields are not applicable or unreported. Lab 5 uses the original saved resource table rather than inconsistent prose. The plot is from the original AG News notebook. New experimental outputs are local and git-ignored.
