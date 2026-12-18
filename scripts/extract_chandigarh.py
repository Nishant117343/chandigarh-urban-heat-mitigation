import ee

ee.Initialize(project="keen-mission-517212-j7")

# Chandigarh UT + peri-urban buffer [west, south, east, north]
roi = ee.Geometry.Rectangle([76.68, 30.65, 76.86, 30.81])
start_date = "2026-04-01"
end_date = "2026-06-30"

# 1. Target: Landsat 8 & 9 Land Surface Temperature (Celsius)
def prep_landsat(img):
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
    lst = (
        img.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("LST_C")
    )
    return lst.updateMask(clear)

l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
lst_img = (
    l8.merge(l9)
    .filterBounds(roi)
    .filterDate(start_date, end_date)
    .map(prep_landsat)
    .median()
)

# 2. Actionable Urban Levers: Sentinel-2 (NDVI, NDBI, NDWI, Albedo)
def prep_s2(img):
    scl = img.select("SCL")
    clear = (
        scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    )
    sr = img.select(["B2", "B3", "B4", "B8", "B11", "B12"]).multiply(0.0001)
    ndvi = sr.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = sr.normalizedDifference(["B11", "B8"]).rename("NDBI")
    ndwi = sr.normalizedDifference(["B3", "B8"]).rename("NDWI")
    albedo = (
        sr.select("B2").multiply(0.356)
        .add(sr.select("B4").multiply(0.130))
        .add(sr.select("B8").multiply(0.373))
        .add(sr.select("B11").multiply(0.085))
        .add(sr.select("B12").multiply(0.072))
        .subtract(0.0018)
        .rename("Albedo")
    )
    return ee.Image.cat([ndvi, ndbi, ndwi, albedo]).updateMask(clear)

s2_img = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(roi)
    .filterDate(start_date, end_date)
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    .map(prep_s2)
    .median()
)

# 3. 3D Urban Form & Exposure: GHSL
built_frac = (
    ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020")
    .select("built_surface")
    .unmask(0)
    .divide(10000.0)
    .rename("built_surface_frac")
)
built_height = (
    ee.Image("JRC/GHSL/P2023A/GHS_BUILT_H/2018")
    .select("built_height")
    .unmask(0)
    .rename("built_height_m")
)
population = (
    ee.Image("JRC/GHSL/P2023A/GHS_POP/2020")
    .select("population_count")
    .unmask(0)
    .rename("population")
)

# 4. Fixed Geography: Copernicus 30m DEM & Distance to Water
elevation = (
    ee.ImageCollection("COPERNICUS/DEM/GLO30")
    .filterBounds(roi)
    .select("DEM")
    .mosaic()
    .rename("elevation_m")
)
water_mask = (
    ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    .select("occurrence")
    .unmask(0)
    .gt(20)
    .reproject(crs="EPSG:32643", scale=100)
)
dist_water = (
    water_mask.fastDistanceTransform(256)
    .sqrt()
    .multiply(100)
    .rename("dist_to_water_m")
)

# 5. Matched Weather Context: ERA5-Land Daily Aggregated
era5 = (
    ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    .filterBounds(roi)
    .filterDate(start_date, end_date)
)
air_temp = era5.select("temperature_2m").mean().subtract(273.15).rename("AirTemp_C")
wind_speed = (
    era5.map(
        lambda img: img.select("u_component_of_wind_10m")
        .hypot(img.select("v_component_of_wind_10m"))
        .rename("WindSpeed_ms")
    )
    .mean()
)
solar_rad = (
    era5.select("surface_solar_radiation_downwards_sum")
    .mean()
    .divide(86400.0)
    .rename("SolarRad_Wm2")
)

# Stack all 13 bands + coordinates and sample every 100m grid cell
stacked = ee.Image.cat([
    lst_img,
    s2_img,
    built_frac,
    built_height,
    elevation,
    dist_water,
    population,
    air_temp,
    wind_speed,
    solar_rad,
    ee.Image.pixelLonLat(),
])

samples = stacked.sample(
    region=roi,
    projection="EPSG:32643",
    scale=100,
    geometries=False,
    dropNulls=True,
)

task = ee.batch.Export.table.toDrive(
    collection=samples,
    description="Chandigarh_UrbanHeat_100m",
    folder="UrbanHeatProject",
    fileNamePrefix="chandigarh_heat_dataset_100m",
    fileFormat="CSV",
)
task.start()
print("Export started! Task ID:", task.id)