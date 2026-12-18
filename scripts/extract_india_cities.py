import ee

ee.Initialize(project="keen-mission-517212-j7")

cities = {
    "chandigarh": (30.7333, 76.7794),
    "delhi": (28.6139, 77.2090),
    "patna": (25.5941, 85.1376),
    "jaipur": (26.9124, 75.7873),
    "ahmedabad": (23.0225, 72.5714),
    "nagpur": (21.1458, 79.0882),
    "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "mumbai": (19.0760, 72.8777),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "dehradun": (30.3165, 78.0322),
}

t0, t1 = "2026-04-01", "2026-07-01"
half_deg = 0.06

def mask_ls(img):
    qa = img.select("QA_PIXEL")
    m = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
    lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("LST_C")
    return lst.updateMask(m)

def mask_s2(img):
    scl = img.select("SCL")
    m = scl.neq(1).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return img.select(["B2", "B3", "B4", "B8", "B11", "B12"]).multiply(0.0001).updateMask(m)

built_s = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020").select("built_surface").divide(10000).unmask(0).rename("built_surface_frac")
built_h = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_H").first().select("built_height").unmask(0).rename("built_height_m")
pop = ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count").unmask(0).rename("population")
gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(20).selfMask()

era_col = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(t0, t1)
air_t = era_col.select("temperature_2m").mean().subtract(273.15).rename("AirTemp_C")
dew_t = era_col.select("dewpoint_temperature_2m").mean().subtract(273.15).rename("Dewpoint_C")
solar = era_col.select("surface_solar_radiation_downwards_sum").sum().divide(91 * 86400).rename("SolarRad_Wm2")
wind = era_col.select("u_component_of_wind_10m").mean().hypot(era_col.select("v_component_of_wind_10m").mean()).rename("WindSpeed_ms")
era = air_t.addBands([dew_t, solar, wind])
era = era.unmask(era.focalMean(25000, "circle", "meters"))

for name, (lat, lon) in cities.items():
    roi = ee.Geometry.Rectangle([lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg])

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(roi).filterDate(t0, t1)
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(roi).filterDate(t0, t1)
    lst = l8.merge(l9).map(mask_ls).median()

    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi).filterDate(t0, t1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)).map(mask_s2).median()
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = s2.normalizedDifference(["B11", "B8"]).rename("NDBI")
    ndwi = s2.normalizedDifference(["B3", "B8"]).rename("NDWI")
    alb = s2.expression("0.356*b2 + 0.130*b4 + 0.373*b8 + 0.085*b11 + 0.072*b12 - 0.0018", {
        "b2": s2.select("B2"), "b4": s2.select("B4"), "b8": s2.select("B8"),
        "b11": s2.select("B11"), "b12": s2.select("B12"),
    }).clamp(0, 1).rename("Albedo")
    opt = ndvi.addBands([ndbi, ndwi, alb]).focalMean(50, "square", "meters")

    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).select("DEM").mosaic().rename("elevation_m")
    d_wat = gsw.fastDistanceTransform(512).sqrt().multiply(30).unmask(15000).rename("dist_to_water_m")

    stack = ee.Image.cat([lst, opt, built_s, built_h, pop, dem, d_wat, era, ee.Image.pixelLonLat()])
    pts = stack.sample(region=roi, scale=100, geometries=False, tileScale=4).map(lambda f: f.set("city", name))

    task = ee.batch.Export.table.toDrive(
        collection=pts,
        description=f"heat_{name}_100m",
        folder="india_heat_100m",
        fileNamePrefix=f"{name}_heat_100m",
        fileFormat="CSV",
    )
    task.start()
    print(f"started: {name}")