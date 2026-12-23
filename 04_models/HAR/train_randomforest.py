from sklearn.ensemble import RandomForestRegressor

from dataset import read_data
from training import run_experiment


# Reading Data
data = read_data()

# Parameter Setting
model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=3)
grid = {
    "max_depth": [5, 10],
    "min_samples_leaf": [10, 50],
}

# Model Training and Evaluation
run_experiment("RandomForest", data, model, grid)
