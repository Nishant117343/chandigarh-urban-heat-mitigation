import numpy as np
import pandas as pd
import shap
from scipy.spatial import cKDTree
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

m = XGBRegressor()
m.load_model("models/chandigarh_xgb_5fold.json")

x = df[cols]
pop = df[df["population"] > 5]
idx = pop["LST_C"].idxmax() if not pop.empty else df["LST_C"].idxmax()
hot = x.loc[[idx]]

exp = shap.TreeExplainer(m)
base = float(np.squeeze(exp.expected_value))
sv = exp.shap_values(hot)[0]
pred = float(m.predict(hot)[0])

print(f"hotspot ({df.loc[idx, 'latitude']:.4f}, {df.loc[idx, 'longitude']:.4f})")
print(f"actual: {df.loc[idx, 'LST_C']:.2f} C | pred: {pred:.2f} C | base: {base:.2f} C")
for c, v, s in sorted(zip(cols, hot.iloc[0], sv), key=lambda t: abs(t[2]), reverse=True):
    print(f"  {c:<22} val={v:>8.3f}  shap={s:+.2f} C")

dn = min(hot["NDVI"].iloc[0] + 0.20, 0.85) - hot["NDVI"].iloc[0]
db = max(hot["NDBI"].iloc[0] - 0.10, -0.30) - hot["NDBI"].iloc[0]
da = min(hot["Albedo"].iloc[0] + 0.15, 0.65) - hot["Albedo"].iloc[0]

s1 = hot.copy()
s1["NDVI"] += dn
s1["NDVI_300"] += dn / 9
s1["NDVI_500"] += dn / 25
s1["NDBI"] += db
s1["NDBI_300"] += db / 9
s1["NDBI_500"] += db / 25
p1 = float(m.predict(s1)[0])

s2 = hot.copy()
s2["NDVI"] += dn
s2["NDVI_300"] += dn
s2["NDVI_500"] += dn * (9 / 25)
s2["NDBI"] += db
s2["NDBI_300"] += db
s2["NDBI_500"] += db * (9 / 25)
p2 = float(m.predict(s2)[0])

s3 = hot.copy()
s3["Albedo"] += da
s3["Albedo_300"] += da / 9
s3["Albedo_500"] += da / 25
p3 = float(m.predict(s3)[0])

print(f"\nsim 1 (100m cell +0.20 NDVI, -0.10 NDBI): {pred:.2f} C -> {p1:.2f} C (delta {p1 - pred:+.2f} C)")
print(f"sim 2 (300m zone +0.20 NDVI, -0.10 NDBI): {pred:.2f} C -> {p2:.2f} C (delta {p2 - pred:+.2f} C)")
print(f"sim 3 (100m cell +0.15 Albedo only)     : {pred:.2f} C -> {p3:.2f} C (delta {p3 - pred:+.2f} C)")