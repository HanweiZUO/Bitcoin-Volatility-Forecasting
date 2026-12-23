from xgboost import XGBRegressor

from training import run


# Parameter Setting
model = XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=1)

# Model Training
run("XGBoost", model)
