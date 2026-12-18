from contextlib import asynccontextmanager
import os
import joblib
import numpy as np
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from xgboost import XGBRegressor

st = {}

pkgs = [
    ("cool_roof", 0.60, 0.00),
    ("urban_green", 0.00, 0.40),
    ("hybrid_light", 0.30, 0.20),
    ("hybrid_full", 0.60, 0.40),
]

def upper_hull(pts):
    pts = sorted(pts, key=lambda t: (t[1], -t[2]))
    nd, best = [], -1.0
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

def prep_opt(df, cols, model):
    cand = df[df["population"] >= 10].nlargest(200, "risk_score").copy()
    c_idx = cand.index.to_numpy()
    evals = {}
    for name, ur, ug in pkgs:
        s = cand[cols].copy()
        imp = np.maximum(cand["built_surface_frac"].to_numpy(), ((cand["NDBI"].to_numpy() + 0.10) / 0.50).clip(0.15, 0.85))
        opn = (1.0 - cand["built_surface_frac"].to_numpy() - cand["w_ndwi"].to_numpy()).clip(0.10, 0.90)
        cst = (ur * imp * 10000.0 * 380.0 + ug * opn * 10000.0 * 60.0) / 1e5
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
        dt = np.maximum(cand["pred_lst"].to_numpy() - model.predict(s), 0.0)
        ben = cand["population"].to_numpy() * dt
        evals[name] = (dt, ben, cst, dn, db, da)

    edges = []
    for j in range(len(cand)):
        pts = [("none", 0.0, 0.0)]
        for name, _, _ in pkgs:
            _, ben, cst, _, _, _ = evals[name]
            if ben[j] > 0.0 and cst[j] > 0.0:
                pts.append((name, float(cst[j]), float(ben[j])))
        h = upper_hull(pts)
        for k in range(len(h) - 1):
            u, c0, b0 = h[k]
            v, c1, b1 = h[k + 1]
            edges.append(((b1 - b0) / (c1 - c0), j, u, v, c1 - c0))
    edges.sort(key=lambda t: t[0], reverse=True)
    return c_idx, evals, edges

@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load("data/chandigarh_ready.joblib")
    model = XGBRegressor()
    model.load_model("models/chandigarh_xgb_final.json")
    df = bundle["df"]
    cols = bundle["cols"]
    c_idx, evals, edges = prep_opt(df, cols, model)

    grid = [
        [
            int(r.cell_id),
            round(float(r.latitude), 5),
            round(float(r.longitude), 5),
            round(float(r.pred_lst), 2),
            round(float(r.population), 1),
            round(float(r.risk_score), 3),
        ]
        for r in df[["cell_id", "latitude", "longitude", "pred_lst", "population", "risk_score"]].itertuples(index=False)
    ]

    st.update({
        "df": df,
        "cols": cols,
        "i9": bundle["i9"],
        "i25": bundle["i25"],
        "model": model,
        "exp": shap.TreeExplainer(model),
        "c_idx": c_idx,
        "evals": evals,
        "edges": edges,
        "grid": grid,
    })
    yield
    st.clear()

app = FastAPI(title="Chandigarh Urban Heat Mitigation API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class SimReq(BaseModel):
    cell_id: int
    d_ndvi: float = 0.20
    d_ndbi: float = -0.10
    d_albedo: float = 0.00
    zone: str = "100m"

class OptReq(BaseModel):
    budget_lakh: float = 500.0

@app.get("/")
def root():
    if os.path.exists("web/index.html"):
        return FileResponse("web/index.html")
    return {"status": "ok", "city": "Chandigarh", "cells": len(st["df"])}

@app.get("/grid")
def get_grid():
    df = st["df"]
    return {
        "fields": ["cell_id", "lat", "lon", "lst", "pop", "risk"],
        "center": [round(float(df["latitude"].mean()), 5), round(float(df["longitude"].mean()), 5)],
        "lst_min": round(float(df["pred_lst"].min()), 2),
        "lst_max": round(float(df["pred_lst"].max()), 2),
        "cells": st["grid"],
    }

@app.get("/cell/{cell_id}")
def get_cell(cell_id: int):
    df, cols = st["df"], st["cols"]
    if cell_id < 0 or cell_id >= len(df):
        raise HTTPException(status_code=404, detail="cell_id out of range")
    row = df.iloc[cell_id]
    x_row = df.iloc[[cell_id]][cols]
    sv = st["exp"].shap_values(x_row)[0]
    base = float(np.squeeze(st["exp"].expected_value))
    drivers = [
        {"feature": c, "value": round(float(x_row[c].iloc[0]), 3), "shap_c": round(float(s), 2)}
        for c, s in sorted(zip(cols, sv), key=lambda t: abs(t[1]), reverse=True)
    ]
    return {
        "cell_id": cell_id,
        "lat": round(float(row["latitude"]), 5),
        "lon": round(float(row["longitude"]), 5),
        "actual_lst": round(float(row["LST_C"]), 2),
        "pred_lst": round(float(row["pred_lst"]), 2),
        "base_lst": round(base, 2),
        "population": round(float(row["population"]), 1),
        "risk_score": round(float(row["risk_score"]), 3),
        "drivers": drivers[:8],
    }

@app.post("/simulate")
def simulate(req: SimReq):
    df, cols, model = st["df"], st["cols"], st["model"]
    if req.cell_id < 0 or req.cell_id >= len(df):
        raise HTTPException(status_code=404, detail="cell_id out of range")
    s = df.iloc[[req.cell_id]][cols].copy()
    base = float(df.iloc[req.cell_id]["pred_lst"])

    dn = float(np.clip(s["NDVI"].iloc[0] + req.d_ndvi, -0.20, 0.85) - s["NDVI"].iloc[0])
    db = float(np.clip(s["NDBI"].iloc[0] + req.d_ndbi, -0.30, 0.60) - s["NDBI"].iloc[0])
    da = float(np.clip(s["Albedo"].iloc[0] + req.d_albedo, 0.05, 0.65) - s["Albedo"].iloc[0])

    f3, f5 = (1.0, 9.0 / 25.0) if req.zone == "300m" else (1.0 / 9.0, 1.0 / 25.0)
    s["NDVI"] += dn
    s["NDVI_300"] += dn * f3
    s["NDVI_500"] += dn * f5
    s["NDBI"] += db
    s["NDBI_300"] += db * f3
    s["NDBI_500"] += db * f5
    s["Albedo"] += da
    s["Albedo_300"] += da * f3
    s["Albedo_500"] += da * f5

    new_lst = float(model.predict(s)[0])
    return {
        "cell_id": req.cell_id,
        "zone": req.zone,
        "base_lst": round(base, 2),
        "new_lst": round(new_lst, 2),
        "delta_c": round(new_lst - base, 2),
    }

@app.post("/optimize")
def optimize(req: OptReq):
    budget = max(0.0, float(req.budget_lakh))
    df, cols, model = st["df"], st["cols"], st["model"]
    c_idx, evals, edges = st["c_idx"], st["evals"], st["edges"]
    i9, i25 = st["i9"], st["i25"]

    chosen = ["none"] * len(c_idx)
    spent = 0.0
    for _, j, u, v, dc in edges:
        if chosen[j] == u and spent + dc <= budget:
            chosen[j] = v
            spent += dc

    ndvi = df["NDVI"].to_numpy().copy()
    ndbi = df["NDBI"].to_numpy().copy()
    alb = df["Albedo"].to_numpy().copy()

    t_idx, rows = [], []
    for j, idx in enumerate(c_idx):
        name = chosen[j]
        if name == "none":
            continue
        dt, _, cst, dn, db, da = evals[name]
        ndvi[idx] += dn[j]
        ndbi[idx] += db[j]
        alb[idx] += da[j]
        t_idx.append(int(idx))
        rows.append({
            "cell_id": int(idx),
            "lat": round(float(df.iloc[idx]["latitude"]), 5),
            "lon": round(float(df.iloc[idx]["longitude"]), 5),
            "population": round(float(df.iloc[idx]["population"]), 1),
            "base_lst": round(float(df.iloc[idx]["pred_lst"]), 2),
            "strategy": name,
            "cost_lakh": round(float(cst[j]), 2),
            "solo_drop_c": round(float(dt[j]), 2),
        })

    if not t_idx:
        return {"budget_lakh": budget, "spent_lakh": 0.0, "cells_treated": 0, "population_cooled": 0, "mean_joint_drop_c": 0.0, "counts": {}, "plan": []}

    sub = df.iloc[t_idx][cols].copy()
    sub["NDVI"] = ndvi[t_idx]
    sub["NDBI"] = ndbi[t_idx]
    sub["Albedo"] = alb[t_idx]
    sub["NDVI_300"] = ndvi[i9[t_idx]].mean(axis=1)
    sub["NDVI_500"] = ndvi[i25[t_idx]].mean(axis=1)
    sub["NDBI_300"] = ndbi[i9[t_idx]].mean(axis=1)
    sub["NDBI_500"] = ndbi[i25[t_idx]].mean(axis=1)
    sub["Albedo_300"] = alb[i9[t_idx]].mean(axis=1)
    sub["Albedo_500"] = alb[i25[t_idx]].mean(axis=1)

    new_lst = model.predict(sub)
    counts = {}
    for r, nl in zip(rows, new_lst):
        drop = round(max(r["base_lst"] - float(nl), 0.0), 2)
        r["new_lst"] = round(float(nl), 2)
        r["joint_drop_c"] = drop
        counts[r["strategy"]] = counts.get(r["strategy"], 0) + 1

    rows.sort(key=lambda r: r["joint_drop_c"], reverse=True)
    return {
        "budget_lakh": round(budget, 1),
        "spent_lakh": round(spent, 1),
        "cells_treated": len(rows),
        "population_cooled": round(sum(r["population"] for r in rows)),
        "mean_joint_drop_c": round(float(np.mean([r["joint_drop_c"] for r in rows])), 2),
        "counts": counts,
        "plan": rows,
    }