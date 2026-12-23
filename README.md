# Bitcoin Volatility Forecasting

The raw data is included. Open a terminal in the project folder and run these commands with Python 3.13.

```bash
python -m pip install -r requirements.txt
python run.py verify
```

This prepares the data, builds the EDA report and recalculates the scores using the saved predictions.

- `python run.py prepare` stops after data preparation and EDA.
- `python run.py train` retrains all models and replaces the saved predictions.
