from sklearn.ensemble import RandomForestRegressor

from training import run


# Parameter Setting
model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=1)

# Model Training
run("RandomForest", model)
