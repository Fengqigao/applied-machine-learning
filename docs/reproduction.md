# Reproduction

Open the notebooks in Jupyter with the kernel working directory set to the individual experiment folder. A Python 3.11 environment is recommended; the supplied requirements are a practical starting configuration, not a fully resolved lockfile. Install a compatible PyTorch/torchvision pair for your hardware. An internet connection is needed on first use unless datasets and model weights are already installed/cached.

| Project | Dataset | Data acquisition |
|---|---|---|
| 01 | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | Save the original `adult.data` in `01-tabular-data-analysis/data/` or use the original URL in the notebook. |
| 02 | [UCI Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | UCI ZIP loader (or place the semicolon-delimited original `data.csv` in `02-logistic-regression-from-scratch/data/`). |
| 03 | [UCI Obesity Levels](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) | UCI ZIP loader (or place `ObesityDataSet_raw_and_data_sinthetic.csv` in `03-deep-neural-networks/data/`). |
| 04 | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | torchvision downloads the original archive when local `04-cnn-transfer-learning/data/oxford-iiit-pet.zip` is absent. ImageNet weights also download through torchvision. |
| 05 | [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | Hugging Face Hub downloads the two official Parquet files if absent; alternatively put `train-00000-of-00001.parquet` and `test-00000-of-00001.parquet` in `05-transformer-lora-finetuning/data/`. DistilBERT downloads separately. |

Dataset downloads were not verified against the live endpoints in this environment. Use the manual paths if a provider changes its layout. Raw datasets, pretrained checkpoints and article/image examples are not redistributed. Consult upstream data and model terms.

## Protocols

- **01:** corrected missing-value treatment; two Random Forests share a stratified split, fit one-hot encoding on training rows only. The original numbers are invalid as results of the corrected notebook, so no accuracy is advertised. Model scores are descriptive, not calibrated probabilities or causal effects. Reported native country does not establish birthplace or citizenship.
- **02:** custom OvA/OvO logistic regression, training-only preprocessing and three-fold CV, 80/20 stratified test split. Solver budgets differ; measured timing is not a controlled speedup. Do not use the model to automate adverse decisions.
- **03:** deduplicated tabular data (2,087 rows) with stratified train/validation/test. Eight training-parameter settings and eight architectural settings; select by validation macro-F1. Height and Weight are closely related to class definition, as shown by ablation; no clinical or external validity claim.
- **04:** official trainval/test split, a stratified train/validation split, two CNN families and two training strategies. CUDA is required by default; set `ALLOW_CPU=True` only if the slower CPU experiment is intentional. `RUN_EXTRA_TUNING=False` is the default. Progressive/full optional runs have no historical results. Cached features and checkpoint timings have distinct scopes; pretraining overlap and external validity were not established.
- **05:** official test set kept separate, stratified train/validation; three frozen, three LoRA, one full fine-tuning reference, three epochs each. Keep `INCLUDE_FULL_REFERENCE=True` to reproduce the reference. Set `REUSE_COMPLETED=False` to retrain rather than reuse existing completed runs. LoRA adapter sizes exclude the shared base; timing is forward-only for fixed GPU-resident batches. New runs are in `runs/` for 04 and 05. In notebooks 02 and 03 numerical results are displayed inline.

## Historical artifacts

All historical numbers are transcribed from the supplied saved output tables, not regenerated. Test data and original checkpoints were not supplied for reproduction. The historical notes for Lab 5 contained conflicting training-time numbers; the output table (training-only time) is used consistently here. DistilBERT LoRA parameters and checkpoint size do not imply 1% total inference memory. The original source Notebook outputs had no execution counts; they are retained as an archive rather than proof of a clean rerun. The original Lab 4 image example grids and Lab 5 article examples are omitted from saved public outputs.

## Validation

The ZIP includes source checks and a verification report in `docs/verification.md`. A real-data end-to-end rerun and deep-learning training are not claimed. Use a fresh environment, obtain datasets from their sources, run each notebook sequentially, and review output differences before presenting new metrics.
