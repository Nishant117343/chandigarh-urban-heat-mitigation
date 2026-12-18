import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

df = pd.read_csv("data/chandigarh_heat_dataset_100m.csv")
df["w_ndwi"] = df["NDWI"].clip(lower=0)

xy = np.column_stack([df["latitude"] * 111320, df["longitude"] * 95800])
kd = cKDTree(xy)
_, i9 = kd.query(xy, k=9)
_, i25 = kd.query(xy, k=25)

for c in ["NDVI", "NDBI", "Albedo", "built_surface_frac"]:
    v = df[c].to_numpy()
    df[f"{c}_300"] = v[i9].mean(axis=1)
    df[f"{c}_500"] = v[i25].mean(axis=1)

cols = [
    "NDVI",
    "NDBI",
    "w_ndwi",
    "Albedo",
    "built_surface_frac",
    "built_height_m",
    "elevation_m",
    "dist_to_water_m",
    "NDVI_300",
    "NDBI_300",
    "Albedo_300",
    "built_surface_frac_300",
    "NDVI_500",
    "NDBI_500",
    "Albedo_500",
    "built_surface_frac_500",
]

x = df[cols]
y = df["LST_C"].to_numpy()

blat = ((df["latitude"] - df["latitude"].min()) // 0.02).astype(int)
blon = ((df["longitude"] - df["longitude"].min()) // 0.02).astype(int)
grp = (blat.astype(str) + "_" + blon.astype(str)).to_numpy()

mc = {
    "NDVI": -1,
    "NDBI": 1,
    "w_ndwi": -1,
    "built_surface_frac": 1,
}

params = dict(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    max_bin=512,
    monotone_constraints=mc,
    random_state=42,
    n_jobs=-1,
)

gkf = GroupKFold(n_splits=5)
rm, ma, r2 = [], [], []

for f, (tr, te) in enumerate(gkf.split(x, y, grp), 1):
    m = XGBRegressor(**params)
    m.fit(x.iloc[tr], y[tr])
    p = m.predict(x.iloc[te])
    e1 = root_mean_squared_error(y[te], p)
    e2 = mean_absolute_error(y[te], p)
    e3 = r2_score(y[te], p)
    rm.append(e1)
    ma.append(e2)
    r2.append(e3)
    print(f"fold {f}: rmse={e1:.3f} C | mae={e2:.3f} C | r2={e3:.3f}")

print(f"\nmean  : rmse={np.mean(rm):.3f} +/- {np.std(rm):.3f} C")
print(f"        mae ={np.mean(ma):.3f} +/- {np.std(ma):.3f} C")
print(f"        r2  ={np.mean(r2):.3f} +/- {np.std(r2):.3f}")

final = XGBRegressor(**params)
final.fit(x, y)
final.save_model("models/chandigarh_xgb_5fold.json")
print("\nsaved: models/chandigarh_xgb_5fold.json")