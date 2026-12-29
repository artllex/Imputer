# Imputer

Fit column-specific missing-value strategies on mixed pandas data.

## How to use it

The implementation supports explicit mappings, multiple imputation and a predictive mean matching path. Disable save_plots for a file-free run. If enabled, reports can contain statistics derived from the input.

## Predictor selection

For a column configured with `pmm`, the transformer uses its observed rows to select predictors with recursive feature elimination. It uses a LightGBM classifier for binary targets and a regressor otherwise. It then fits a separate autoimpute model for each target column on a bounded sample. Multiple numeric PMM draws are averaged, so the final value need not be an observed donor value.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment. All inputs are synthetic.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

The test uses mean imputation on training values centered at 2. A held-out value of 1000 must not change the learned replacement. This does not validate every imputation strategy.

[Implementation](imputer.py) · [Example](example.py) · [Tests](test_transformer.py)

## Scope

Standalone research code adapted from a larger Python workflow. The tests cover the cases above. The implementation retains the original Polish technical notes.

Arkadiusz Pajda · BSD-3-Clause
