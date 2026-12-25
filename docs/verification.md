# Verification report

| Check | Status |
|---|---|
| All five notebook JSON structures and Python cells | Passed structural and syntax checks |
| Lab 1 corrected notebook, end-to-end with temporary seeded synthetic data | Passed; no real-data metrics generated |
| Lab 1 missing-marker and exported two-model metric checks | Passed |
| Lab 2 numerical gradient test | Passed (error 1.63e-8) |
| Lab 2 twelve solver/penalty tests, multiclass checks and scikit-learn L2 comparison | Passed (max score difference 3.71e-6) |
| Real UCI / Oxford / AG News downloads | Not run |
| Full real-data training in Labs 1–5 | Not run |
| PyTorch, CNN, Transformer forward/training run | Not run; PyTorch/torchvision/transformers were not installed in the verification environment |

Classical smoke tests use synthetic examples and do not constitute benchmark results. No fresh model scores were inserted.

Run from the repository root:

```bash
python tests/check_notebooks.py
python tests/verify_classical.py
```

The second test runs Lab 1 in a temporary directory and executes the original Lab 2 synthetic numerical tests. It does not download a dataset or replace historical files. The verification environment used Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, matplotlib 3.10.8 and seaborn 0.13.2. The complete requirements, CUDA combination and data sources were not installed/tested here.
