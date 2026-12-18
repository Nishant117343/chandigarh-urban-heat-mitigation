import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

df = pd.read_csv("data/chandigarh_heat_dataset_100m.csv").reset_index(drop=True)
df["cell_id"] = np.arange(len(df))
df["w_ndwi"] = df["NDWI"].clip(lower=0.0)

xy = np.column_stack([df["latitude"] * 111320.0, df["longitude"] * 95800.0])
kd = cKDTree(xy)
_, i9 = kd.query(xy, k=9)
_, i25 = kd.query(xy, k=25)

for c in ["NDVI", "NDBI", "Albedo", "built_surface_frac"]:
    v = df[c].to_numpy()
    df[f"{c}_300"] = v[i9].mean(axis=1)
    df[f"{c}_500"] = v[i25].mean(axis=1)

cols = [
    "NDVI", "NDBI", "w_ndwi", "Albedo",
    "built_surface_frac", "built_height_m",
    "elevation_m", "dist_to_water_m",
    "NDVI_300", "NDBI_300", "Albedo_300", "built_surface_frac_300",
    "NDVI_500", "NDBI_500", "Albedo_500", "built_surface_frac_500",
]

x = df[cols]
y = df["LST_C"].to_numpy()

blat = ((df["latitude"] - df["latitude"].min()) // 0.02).astype(int)
blon = ((df["longitude"] - df["longitude"].min()) // 0.02).astype(int)
grp = (blat.astype(str) + "_" + blon.astype(str)).to_numpy()

mc = {
    "NDVI": -1, "NDVI_300": -1, "NDVI_500": -1,
    "NDBI": 1, "NDBI_300": 1, "NDBI_500": 1,
    "w_ndwi": -1, "built_surface_frac": 1,
}

params = dict(
    n_estimators=400, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8, max_bin=512,
    monotone_constraints=mc, random_state=42, n_jobs=-1,
)

gkf = GroupKFold(n_splits=5)
rm, ma, r2 = [], [], []
for tr, te in gkf.split(x, y, grp):
    m = XGBRegressor(**params).fit(x.iloc[tr], y[tr])
    p = m.predict(x.iloc[te])
    rm.append(root_mean_squared_error(y[te], p))
    ma.append(mean_absolute_error(y[te], p))
    r2.append(r2_score(y[te], p))

print(f"5-fold spatial CV | rmse={np.mean(rm):.3f}+/-{np.std(rm):.3f} C | mae={np.mean(ma):.3f}+/-{np.std(ma):.3f} C | r2={np.mean(r2):.3f}+/-{np.std(r2):.3f}")

model = XGBRegressor(**params).fit(x, y)
model.save_model("models/chandigarh_xgb_final.json")

df["pred_lst"] = model.predict(x)
lst_n = (df["LST_C"] - df["LST_C"].min()) / (df["LST_C"].max() - df["LST_C"].min())
pop_n = np.log1p(df["population"]) / np.log1p(df["population"].max())
df["risk_score"] = (0.65 * lst_n + 0.35 * pop_n).round(4)

cand = df[df["population"] >= 10].nlargest(200, "risk_score").copy()
c_idx = cand.index.to_numpy()

pkgs = [
    ("cool_roof", 0.60, 0.00),
    ("urban_green", 0.00, 0.40),
    ("hybrid_light", 0.30, 0.20),
    ("hybrid_full", 0.60, 0.40),
]

cost_roof_m2 = 380.0
cost_green_m2 = 60.0

def eval_pkg(sub, ur, ug):
    s = sub[cols].copy()
    imp = np.maximum(sub["built_surface_frac"].to_numpy(), ((sub["NDBI"].to_numpy() + 0.10) / 0.50).clip(0.15, 0.85))
    opn = (1.0 - sub["built_surface_frac"].to_numpy() - sub["w_ndwi"].to_numpy()).clip(0.10, 0.90)

    a_roof = ur * imp * 10000.0
    a_green = ug * opn * 10000.0
    cost_lakh = (a_roof * cost_roof_m2 + a_green * cost_green_m2) / 1e5

    dn = np.minimum(s["NDVI"].to_numpy() + 0.45 * ug * opn, 0.85) - s["NDVI"].to_numpy()
    db = np.maximum(s["NDBI"].to_numpy() - 0.25 * ug * opn, -0.30) - s["NDBI"].to_numpy()
    da = np.minimum(s["Albedo"].to_numpy() + 0.30 * ur * imp, 0.65) - s["Albedo"].to_numpy()

    s["NDVI"] += dn
    s["NDVI_300"] += dn / 9.0
    s["NDVI_500"] += dn / 25.0
    s["NDBI"] += db
    s["NDBI_300"] += db / 9.0
    s["NDBI_500"] += db / 25.0
    s["Albedo"] += da
    s["Albedo_300"] += da / 9.0
    s["Albedo_500"] += da / 25.0

    dt = np.maximum(sub["pred_lst"].to_numpy() - model.predict(s), 0.0)
    ben = sub["population"].to_numpy() * dt
    return dt, ben, cost_lakh, dn, db, da

print("\nScenario evaluation across top 200 populated hotspots:")
print(f"{'scenario':<14} | {'mean drop':>9} | {'max drop':>9} | {'total cost':>12} | {'pop-deg/lakh':>12}")
print("-" * 68)

evals = {}
for name, ur, ug in pkgs:
    dt, ben, cst, dn, db, da = eval_pkg(cand, ur, ug)
    evals[name] = (dt, ben, cst, dn, db, da)
    print(f"{name:<14} | {dt.mean():>7.2f} C | {dt.max():>7.2f} C | {cst.sum():>9.1f} L | {ben.sum() / cst.sum():>12.1f}")

def upper_hull(pts):
    pts = sorted(pts, key=lambda t: (t[1], -t[2]))
    nd = []
    best = -1.0
    for p in pts:
        if p[2] > best:
            nd.append(p)
            best = p[2]
    hull = []
    for p in nd:
        while len(hull) >= 2:
            s1 = (hull[-1][2] - hull[-2][2]) / (hull[-1][1] - hull[-2][1])
            s2 = (p[2] - hull[-1][2]) / (p[1] - hull[-1][1])
            if s2 >= s1:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull

budget_lakh = 500.0
edges = []
for j in range(len(cand)):
    pts = [("none", 0.0, 0.0)]
    for name, _, _ in pkgs:
        _, ben, cst, _, _, _ = evals[name]
        if ben[j] > 0.0 and cst[j] > 0.0:
            pts.append((name, float(cst[j]), float(ben[j])))
    h = upper_hull(pts)
    for k in range(len(h) - 1):
        u_name, c0, b0 = h[k]
        v_name, c1, b1 = h[k + 1]
        edges.append(((b1 - b0) / (c1 - c0), j, u_name, v_name, c1 - c0, b1 - b0))

edges.sort(key=lambda t: t[0], reverse=True)
chosen = ["none"] * len(cand)
spent = 0.0
for ratio, j, u_name, v_name, dc, dbn in edges:
    if chosen[j] == u_name and spent + dc <= budget_lakh:
        chosen[j] = v_name
        spent += dc

df_sim = df.copy()
plan_rows = []
for j, idx in enumerate(c_idx):
    st = chosen[j]
    if st == "none":
        continue
    dt, ben, cst, dn, db, da = evals[st]
    df_sim.loc[idx, "NDVI"] += dn[j]
    df_sim.loc[idx, "NDBI"] += db[j]
    df_sim.loc[idx, "Albedo"] += da[j]
    plan_rows.append({
        "cell_id": int(df.loc[idx, "cell_id"]),
        "latitude": round(float(df.loc[idx, "latitude"]), 5),
        "longitude": round(float(df.loc[idx, "longitude"]), 5),
        "population": round(float(df.loc[idx, "population"]), 1),
        "base_lst": round(float(df.loc[idx, "pred_lst"]), 2),
        "strategy": st,
        "cost_lakh": round(float(cst[j]), 2),
        "solo_drop_c": round(float(dt[j]), 2),
    })

for c in ["NDVI", "NDBI", "Albedo", "built_surface_frac"]:
    v = df_sim[c].to_numpy()
    df_sim[f"{c}_300"] = v[i9].mean(axis=1)
    df_sim[f"{c}_500"] = v[i25].mean(axis=1)

df_sim["new_lst"] = model.predict(df_sim[cols])
plan = pd.DataFrame(plan_rows)
plan["joint_drop_c"] = (df.loc[plan["cell_id"], "pred_lst"].to_numpy() - df_sim.loc[plan["cell_id"], "new_lst"].to_numpy()).round(2)
plan["new_lst"] = df_sim.loc[plan["cell_id"], "new_lst"].to_numpy().round(2)
plan = plan.sort_values("joint_drop_c", ascending=False).reset_index(drop=True)

print(f"\nOptimal spatial plan (budget={budget_lakh:.0f} L | spent={spent:.1f} L | cells treated={len(plan)}/200):")
print(plan["strategy"].value_counts().to_string())
print(f"mean cooling (solo -> joint): {plan['solo_drop_c'].mean():.2f} C -> {plan['joint_drop_c'].mean():.2f} C")
print(f"population directly cooled  : {plan['population'].sum():,.0f}")
print("\nTop 10 priority interventions:")
print(plan.head(10).to_string(index=False))

plan.to_csv("data/chandigarh_strategy.csv", index=False)
joblib.dump({"df": df, "cols": cols, "i9": i9, "i25": i25}, "data/chandigarh_ready.joblib", compress=3)
print("\nsaved: models/chandigarh_xgb_final.json, data/chandigarh_strategy.csv, data/chandigarh_ready.joblib")