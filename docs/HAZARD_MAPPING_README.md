# IRIS Hazard Mapping Tools

Tools for converting IRIS tropical cyclone tracks into probabilistic wind hazard maps and visualizations.

## Overview

This toolkit provides:

1. **Probabilistic return period wind maps** (10-yr, 100-yr, 500-yr)
2. **Storm track visualizations**
3. **Climate scenario comparison** (baseline vs. future)

Based on methodology from TCRM (Tropical Cyclone Risk Model):
- Rankine vortex wind field generation
- GEV (Generalized Extreme Value) statistics
- Great circle distance gridding

## Installation

```bash
# Install Python dependencies
pip install -r requirements_hazard.txt

# Optional but recommended for better maps
pip install cartopy
```

## Quick Start

### Process baseline scenario:

```bash
# Run everything
./run_climate_scenarios.sh

# Or run individual tools
python tools/iris_hazard_mapping.py \
    --input-dir out_txt/r01-10e-10y/ \
    --output-dir hazard_maps/ \
    --resolution 0.05 \
    --return-periods 10 100 500 \
    --scenario-name baseline

python tools/iris_track_visualization.py \
    --input-dir out_txt/r01-10e-10y/ \
    --output-dir visualizations/ \
    --scenario-name baseline
```

## Tools

### 1. iris_hazard_mapping.py

Generates gridded wind hazard maps from IRIS tracks.

**Inputs:**
- IRIS track text files (e.g., `IRIS_NA_50Y_n0.txt`)

**Outputs:**
- GeoTIFF files: `wind_hazard_<scenario>_<RP>yr.tif`
- NetCDF file: `wind_hazard_<scenario>.nc` (all return periods)

**Key Parameters:**

```bash
--resolution 0.05        # Grid resolution in degrees (~5km)
--return-periods 10 100 500  # Return periods to calculate
--gust-factor 1.0        # 1.0 = sustained, 1.35 = 0.2s gust
--basins NA WP EP        # Limit to specific basins
--scenario-name baseline # Scenario identifier
```

**Wind Field Model:**

Uses Rankine vortex profile calibrated to each storm's structure:

```
For r ≤ RMW:  V(r) = Vmax × (r / RMW)           [solid body rotation]
For r > RMW:  V(r) = Vmax × (RMW / r)^α         [power law decay]

where α = log(Vmax / 17.5) / log(r18 / RMW)    [storm-specific shape]
```

**Statistical Method:**

- Annual maxima aggregation (one max wind per year per grid cell)
- GEV distribution fitting using L-moments or scipy
- Return period calculation: P(V > v) = 1/T where T = return period

### 2. iris_track_visualization.py

Creates maps and statistics of tropical cyclone tracks.

**Outputs:**
- `track_density_<scenario>.png` - Kernel density of all tracks
- `tracks_by_intensity_<scenario>.png` - Individual tracks colored by Saffir-Simpson category
- `intensity_histogram_<scenario>.png` - Distribution of maximum intensities
- `basin_statistics_<scenario>.png` - Storm counts and intensities by basin

**Key Parameters:**

```bash
--max-tracks 500         # Limit plotted tracks for performance
--basins NA WP           # Filter to specific basins
--scenario-name baseline # Scenario identifier
```

## Climate Scenarios Workflow

### Baseline (Current Climate)

1. Run IRIS with current SST/MPI parameters (already done)
2. Process output:
   ```bash
   python tools/iris_hazard_mapping.py --scenario-name baseline \
       --input-dir out_txt/r01-10e-10y/
   ```

### Future Climate (2030, 2050, 2070)

1. **Modify IRIS inputs** for future climate:
   ```python
   # In iris_input.py or rundata preparation:
   # Increase MPI based on SST projections
   # Example: +2°C SST ≈ +10% MPI

   # For 2050 RCP 8.5:
   mpi_2050 = mpi_baseline * 1.10  # Adjust based on climate model
   ```

2. **Re-run IRIS** to generate future synthetic dataset:
   ```bash
   # Modify run/run_iris.py for future scenario
   python run/run_iris.py
   ```

3. **Process future scenario:**
   ```bash
   python tools/iris_hazard_mapping.py --scenario-name 2050_rcp85 \
       --input-dir out_txt/2050_rcp85/
   ```

4. **Compare scenarios:**
   ```python
   import xarray as xr

   baseline = xr.open_dataset('hazard_maps/wind_hazard_baseline.nc')
   future = xr.open_dataset('hazard_maps/wind_hazard_2050_rcp85.nc')

   # Calculate change in 100-year wind
   delta = future.wind_100yr - baseline.wind_100yr
   delta.plot()

   # Calculate shift in return period
   # "Current 1-in-100 becomes 1-in-X in 2050"
   ```

## Output Format Details

### GeoTIFF Files

- **Projection:** EPSG:4326 (WGS84 Geographic)
- **Units:** m/s (meters per second)
- **Compression:** LZW
- **No data value:** 0

Load in QGIS/ArcGIS or programmatically:

```python
import rasterio

with rasterio.open('hazard_maps/wind_hazard_baseline_100yr.tif') as src:
    wind_100yr = src.read(1)
    extent = src.bounds
```

### NetCDF Files

- **Convention:** CF-1.6 compliant
- **Dimensions:** lat, lon
- **Variables:** wind_10yr, wind_100yr, wind_500yr
- **Attributes:** scenario, resolution, method, etc.

Load with xarray:

```python
import xarray as xr

ds = xr.open_dataset('hazard_maps/wind_hazard_baseline.nc')
print(ds)

# Plot 100-year return period
ds.wind_100yr.plot()
```

## Wind Speed Conversions

| m/s | knots | km/h | mph | Saffir-Simpson |
|-----|-------|------|-----|----------------|
| 17.5| 34    | 63   | 39  | Tropical Storm |
| 33  | 64    | 119  | 74  | Category 1     |
| 43  | 83    | 155  | 96  | Category 2     |
| 50  | 97    | 180  | 112 | Category 3     |
| 58  | 113   | 209  | 130 | Category 4     |
| 70+ | 136+  | 252+ | 157+| Category 5     |

## Performance Notes

### Sample Dataset (100 years)
- Processing time: ~5-10 minutes
- Memory: ~2-4 GB RAM
- Grid: 0.05° resolution (global)

### Full Dataset (10,000 years)
- Processing time: ~1-2 hours
- Memory: ~8-16 GB RAM recommended
- Consider regional processing or coarser resolution

### Optimization Tips

1. **Process by basin:**
   ```bash
   python tools/iris_hazard_mapping.py --basins NA --scenario-name baseline_NA
   ```

2. **Use coarser resolution:**
   ```bash
   --resolution 0.1  # ~10km instead of ~5km
   ```

3. **Limit spatial extent:**
   ```bash
   --lon-min -100 --lon-max -60 --lat-min 10 --lat-max 45  # US Atlantic coast
   ```

## Validation

Compare IRIS return period maps against:

1. **Observational products:**
   - NOAA HURDAT2 historical analysis
   - ERA5 reanalysis wind climatology

2. **Other models:**
   - TCRM (Geoscience Australia)
   - IBTrACS-based hazard maps
   - Insurance industry catastrophe models

## References

### IRIS Model:
Sparks, N., & Toumi, R. (2024). The Imperial College Storm Model (IRIS) Dataset.
*Scientific Data*, 11, 424. https://doi.org/10.1038/s41597-024-03250-y

### TCRM Methodology:
Geoscience Australia (2024). Tropical Cyclone Risk Model.
https://github.com/GeoscienceAustralia/tcrm

### Extreme Value Statistics:
Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*.
Springer-Verlag.

## Troubleshooting

**Issue:** scipy not installed
```bash
pip install scipy
```

**Issue:** Out of memory
- Reduce resolution: `--resolution 0.1`
- Process one basin at a time: `--basins NA`
- Use a machine with more RAM

**Issue:** Slow processing
- Use fewer return periods initially: `--return-periods 100`
- Test on small region first: `--lon-min/-max --lat-min/-max`
- Consider parallel processing (modify code to use multiprocessing)

**Issue:** GEV fitting failures
- Script automatically falls back to empirical percentiles
- For more robust fitting, install `lmoments3` package

## Contact

For issues with IRIS model: https://github.com/njsparks/iris

For TCRM methodology questions: https://github.com/GeoscienceAustralia/tcrm
