
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Generate sensor data
rng = np.random.default_rng(42)
N = 6000

temp = rng.uniform(20, 38, N)
hum = rng.uniform(40, 100, N)
rain = rng.uniform(0, 30, N)
wet = rng.uniform(0, 12, N)
disease = rng.integers(0, 2, N)

sev = np.where(
    disease == 1,
    rng.uniform(1, 60, N),
    0
)

score = (
    0.04 * (hum - 70)
    + 0.03 * rain
    + 0.08 * wet
    + 0.03 * sev
    + 0.8 * disease
    - 0.05 * np.abs(temp - 28)
    + rng.normal(0, 0.4, N)
)

q1, q2 = np.quantile(score, [0.4, 0.75])

risk = np.digitize(score, [q1, q2])

FEATS = [
    "temperature",
    "humidity",
    "rainfall",
    "leaf_wetness_hrs",
    "disease_present",
    "severity_pct"
]

df = pd.DataFrame(
    np.c_[temp, hum, rain, wet, disease, sev],
    columns=FEATS
)

df["risk"] = risk

# Split dataset
X_tr, X_te, y_tr, y_te = train_test_split(
    df[FEATS],
    df["risk"],
    test_size=0.2,
    random_state=1,
    stratify=df["risk"]
)

# Train LightGBM
risk_model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=15,
    verbose=-1
)

risk_model.fit(X_tr, y_tr)

# Evaluate
pred = risk_model.predict(X_te)

print(classification_report(y_te, pred))

RISK = ["Low", "Medium", "High"]
