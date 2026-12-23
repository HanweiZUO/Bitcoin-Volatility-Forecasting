from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import read_data
from training import run_experiment


# Reading Data
data = read_data()

# Parameter Setting
model = make_pipeline(StandardScaler(), Ridge())
grid = {
    "ridge__alpha": [0.1, 1, 10, 100, 1000],
}

# Model Training and Evaluation
run_experiment("Ridge", data, model, grid)
