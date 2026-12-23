from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training import run


# Parameter Setting
model = make_pipeline(StandardScaler(), SVR(kernel="linear", cache_size=192))

# Model Training
run("LinearSVR", model)
