import json
import os
import joblib
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
print("Mengunduh dataset...")
df = pd.read_csv(URL).drop_duplicates().reset_index(drop=True)

numeric_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]
X = df[numeric_features + categorical_features].copy()
y = df["charges"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_features),
])

cv = KFold(n_splits=5, shuffle=True, random_state=42)
model_configs = {
    "Ridge Regression": {
        "estimator": Ridge(),
        "params": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
    },
    "Random Forest Regressor": {
        "estimator": RandomForestRegressor(random_state=42),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2, 4],
        },
    },
    "Gradient Boosting Regressor": {
        "estimator": GradientBoostingRegressor(random_state=42),
        "params": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
        },
    },
}

results = []
fitted_grids = {}

for name, cfg in model_configs.items():
    print(f"Melatih & tuning {name}...")
    pipe = Pipeline([("preprocessor", preprocessor), ("model", cfg["estimator"])])
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=cfg["params"],
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    fitted_grids[name] = grid
    y_pred = grid.best_estimator_.predict(X_test)
    results.append({
        "Model": name,
        "RMSE CV (USD)": round(-grid.best_score_, 2),
        "MAE Test (USD)": round(mean_absolute_error(y_test, y_pred), 2),
        "RMSE Test (USD)": round(root_mean_squared_error(y_test, y_pred), 2),
        "R2 Test": round(r2_score(y_test, y_pred), 4),
        "Best Params": grid.best_params_,
    })

results_df = pd.DataFrame(results).sort_values("RMSE Test (USD)").reset_index(drop=True)
print("\n=== Hasil Perbandingan 3 Model ===")
print(results_df.drop(columns=["Best Params"]).to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_pipeline = fitted_grids[best_model_name].best_estimator_

joblib.dump(best_pipeline, "model_asuransi.joblib", compress=3)
model_info = {
    "best_model_name": best_model_name,
    "best_params": fitted_grids[best_model_name].best_params_,
    "metrics_test": {
        "rmse_cv": float(results_df.iloc[0]["RMSE CV (USD)"]),
        "mae_test": float(results_df.iloc[0]["MAE Test (USD)"]),
        "rmse_test": float(results_df.iloc[0]["RMSE Test (USD)"]),
        "r2_test": float(results_df.iloc[0]["R2 Test"]),
    },
    "dataset_rows_clean": int(len(df)),
    "sklearn_version": sklearn.__version__,
    "joblib_version": joblib.__version__,
}
with open("model_info.json", "w", encoding="utf-8") as f:
    json.dump(model_info, f, indent=2)

print(f"\nSelesai! Model terbaik: {best_model_name}")
print("Ukuran model_asuransi.joblib:", os.path.getsize("model_asuransi.joblib"), "bytes")
print("Ukuran model_info.json:", os.path.getsize("model_info.json"), "bytes")