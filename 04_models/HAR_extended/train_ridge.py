from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from training import run


# Parameter Setting
model = make_pipeline(StandardScaler(), Ridge())

# Model Training
run("Ridge", model)
