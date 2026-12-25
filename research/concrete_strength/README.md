# Concrete strength experiment

Compares nine models and a hybrid blending ensemble on the public [UCI concrete dataset](https://doi.org/10.24432/C5PK67), with ordinary and mixture-grouped cross-validation.

```bash
pip install scikit-learn pandas scipy matplotlib "xgboost==3.2.0"
python experiment.py   # about 35 minutes on 4 cores; writes results/folds.json
python summarise.py    # writes results/tables.json and the figures
```

`concrete.csv` is the original file with shorter column names. All numbers in the paper come from `results/tables.json`.
