from xgboost import XGBRegressor

from dataset import read_data
from training import run_experiment


# Reading Data
data = read_data()

# Parameter Setting
model = XGBRegressor(objective='reg:squarederror', tree_method='hist', random_state=42, n_jobs=3)
grid = {
    "max_depth": [2, 4],
    "learning_rate": [0.05],
    "n_estimators": [80, 200],
}

# Model Training and Evaluation
run_experiment("XGBoost", data, model, grid)
