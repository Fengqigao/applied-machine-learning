# Applied Machine Learning

Five CS5324 team coursework projects covering classical ML, neural networks, computer vision and parameter-efficient Transformer fine-tuning.

| Project | Techniques |
|---|---|
| [01 · Tabular data analysis](01-tabular-data-analysis/adult_income.ipynb) | EDA, missing values, Random Forest |
| [02 · Logistic regression](02-logistic-regression-from-scratch/student_dropout.ipynb) | Custom OvA/OvO, GD, SGD, L-BFGS-B, regularization |
| [03 · Deep neural networks](03-deep-neural-networks/tabular_mlp.ipynb) | PyTorch, custom loss, architecture search, ablation |
| [04 · CNN transfer learning](04-cnn-transfer-learning/pet_breed_classification.ipynb) | MobileNetV3, EfficientNet, frozen features, fine-tuning |
| [05 · Transformer fine-tuning](05-transformer-lora-finetuning/ag_news_lora.ipynb) | DistilBERT, LoRA/PEFT, GPU performance |

## Results

Selected historical test results from the original notebooks:

| Experiment | Accuracy | Macro-F1 |
|---|---:|---:|
| Custom Logistic Regression (OvA) | 63.16% | 52.03% |
| Tabular MLP | 97.85% | 97.74% |
| EfficientNet-B0 (frozen) | 92.42% | 92.34% |
| DistilBERT (LoRA) | 93.72% | 93.72% |

LoRA trained only **1.09%** of its model parameters and used **42.1% less peak training GPU allocation** than full fine-tuning in the recorded T4 experiment, with a 0.80 percentage-point macro-F1 reduction.

![AG News test comparison](results/ag_news_test_performance.png)

[All recorded metrics](results/historical_metrics.csv) · [Reproduction and limitations](docs/reproduction.md)

## Run

Python 3.11 recommended. Install dependencies and open the notebooks:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Run cells in order from each experiment's own directory. Public datasets are downloaded or loaded locally; CUDA is recommended for the CNN and Transformer experiments. Lab 1 requires fresh execution after a preprocessing correction.

**Team:** Soarov Chakra Borty, Fengqi Gao, Eric Lankford · SMU CS5324 coursework  
[AI assistance and provenance](docs/provenance.md)
