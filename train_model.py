import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from joblib import dump

# Try import XGBRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Config
DATA_PATH = "https://raw.githubusercontent.com/HasanSarkar02/DMML_Project/main/rent_project.csv"  # Your local CSV file path
TARGET = "rent"

CATEGORICAL = ["location"]
BINARY = ["tiles", "new_building", "lift_available", "service_rent_incld", "public_transport"]
NUMERIC = ["area_sqft", "bedrooms", "floors", "attached_bathrooms", "nonattached_bathrooms", "no_of_balcony"]

N_SPLITS = 5

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def evaluate_regression(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAPE(%)": mape(y_true, y_pred)
    }

print("Loading data...")
df = pd.read_csv(DATA_PATH)

# Basic cleaning and feature engineering
for col in CATEGORICAL + BINARY + NUMERIC:
    if col not in df.columns:
        df[col] = np.nan

for col in BINARY:
    df[col] = df[col].astype(str).str.lower()

# Clip outliers
df[TARGET] = df[TARGET].clip(lower=df[TARGET].quantile(0.01), upper=df[TARGET].quantile(0.99))
df["area_sqft"] = df["area_sqft"].clip(lower=df["area_sqft"].quantile(0.01), upper=df["area_sqft"].quantile(0.99))

# Prepare ML data
X = df.drop(columns=[TARGET])
y = df[TARGET]

cat_cols = [c for c in X.columns if c in CATEGORICAL + BINARY]
num_cols = [c for c in X.columns if c in NUMERIC]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

# Define candidate models
models = {
    "LinearRegression": LinearRegression(),
    "RidgeCV": RidgeCV(alphas=np.logspace(-3, 3, 20)),
    "LassoCV": LassoCV(alphas=np.logspace(-3, 2, 30), cv=5, random_state=RANDOM_STATE),
    "ElasticNetCV": ElasticNetCV(alphas=np.logspace(-3, 2, 20), l1_ratio=[.1, .5, .9], cv=5, random_state=RANDOM_STATE),
    "RandomForest": RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    "KNN": KNeighborsRegressor(n_neighbors=7),
    "SVR_rbf": SVR(kernel="rbf", C=10, epsilon=0.2),
}

if HAS_XGB:
    models["XGBoost"] = XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, tree_method="hist"
    )

print("Running cross-validation to compare models...")
results = []
scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    scores = cross_validate(pipe, X_train, y_train, cv=kf, scoring=scoring, n_jobs=-1)
    results.append({
        "model": name,
        "cv_MAE": -scores["test_mae"].mean(),
        "cv_RMSE": -scores["test_rmse"].mean(),
        "cv_R2": scores["test_r2"].mean()
    })

cv_df = pd.DataFrame(results).sort_values(by="cv_RMSE")
print(cv_df)

best_model_name = cv_df.iloc[0]["model"]
print(f"Best model: {best_model_name}")

best_pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", models[best_model_name])])
print("Training best model on full training data...")
best_pipe.fit(X_train, y_train)

print("Evaluating on test set...")
y_pred = best_pipe.predict(X_test)
metrics = evaluate_regression(y_test, y_pred)
print("Test metrics:", metrics)

print("Saving model pipeline...")
dump(best_pipe, "bd_rent_model.joblib")
print("Model saved as bd_rent_model.joblib")
