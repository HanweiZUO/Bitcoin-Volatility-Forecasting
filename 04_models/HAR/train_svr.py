from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import read_data
from training import run_experiment


# Reading Data
data = read_data()

# Parameter Setting
model = make_pipeline(StandardScaler(), SVR(kernel='rbf', cache_size=512))
grid = {
    "svr__C": [0.3, 1.0],
    "svr__epsilon": [0.08, 0.15],
    "svr__gamma": ["scale"],
}

# Model Training and Evaluation
run_experiment("SVR", data, model, grid)
