# Applied Machine Learning

Five SMU CS5324 team projects covering classical ML, deep learning, computer vision and parameter-efficient Transformer fine-tuning.

| Project | Techniques |
|---|---|
| [01 · Tabular data analysis](01-tabular-data-analysis/adult_income.ipynb) | EDA, missing-value handling, Random Forest |
| [02 · Logistic regression](02-logistic-regression-from-scratch/student_dropout.ipynb) | Custom OvA/OvO, GD, SGD, L-BFGS-B, regularization |
| [03 · Deep neural networks](03-deep-neural-networks/tabular_mlp.ipynb) | PyTorch, custom loss, architecture search, ablation |
| [04 · CNN transfer learning](04-cnn-transfer-learning/pet_breed_classification.ipynb) | MobileNetV3, EfficientNet, frozen features, fine-tuning |
| [05 · Transformer fine-tuning](05-transformer-lora-finetuning/ag_news_lora.ipynb) | DistilBERT, LoRA/PEFT, GPU benchmarking |

## Results

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| Random Forest (Adult Income) | 73.70% | — |
| Custom Logistic Regression (OvA) | 63.16% | 52.03% |
| Tabular MLP | 97.85% | 97.74% |
| EfficientNet-B0 (frozen) | 92.42% | 92.34% |
| DistilBERT (LoRA) | 93.72% | 93.72% |

- **Random Forest:** adding marital status increased balanced accuracy from 67.16% to 77.71%.
- **LoRA:** trained 1.09% of model parameters, reducing peak training GPU memory by 42.1% versus full fine-tuning, with a 0.80 percentage-point macro-F1 reduction.

![AG News test comparison](results/ag_news_test_performance.png)

[Recorded test metrics](results/historical_metrics.csv) · [Data and reproducibility](docs/reproduction.md)

## Run

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Run each notebook from its own folder. The datasets are obtained from public sources; CUDA is recommended for CNN and Transformer training.

**Team:** Soarov Chakra Borty, Fengqi Gao, Eric Lankford · SMU CS5324 coursework  
[Credits and AI assistance](docs/provenance.md)
