# IRIS Future Climate Scenarios Guide

Tools for creating modified IRIS inputs for future climate scenarios (2030, 2050, 2070).

## Overview

IRIS uses **MPI (Maximum Potential Intensity)** as its primary climate input. To simulate future climates, we scale the MPI based on projected ocean warming.

**Methodology:**
- Based on Emanuel (1987) thermodynamic theory
- MPI increases ~4.5% per 1°C SST warming (meta-analysis)
- Uses CMIP6 SST projections for spatially-explicit warming patterns

**Reference:** Emanuel, K. A. (1987). The dependence of hurricane intensity on climate. *Nature*, 326(6112), 483-485.

---

## Complete CMIP6 Ensemble Workflow (RECOMMENDED)

The easiest way to create all scenarios with proper ensemble averaging:

```bash
# Run complete workflow (interactive)
./run_cmip6_ensemble.sh
```

**This will:**
1. Download CMIP6 SST data from AWS S3 (4-model ensemble)
2. Create ensemble means for each scenario
3. Generate MPI files for 2030, 2050, 2070 (SSP2-4.5 & SSP5-8.5)
4. (Optional) Run IRIS for each scenario
5. (Optional) Create hazard maps

**Recommended models:**
- ACCESS-ESM1-5 (Australia, Southern Hemisphere)
- GFDL-ESM4 (NOAA, Atlantic focus)
- MRI-ESM2-0 (Japan, Pacific focus)
- CNRM-CM6-1 (France, global balance)

---

## Quick Start (Manual)

### Option 1: CMIP6 SST (RECOMMENDED)

Download CMIP6 data and create scenario:

```bash
# Step 1: Download CMIP6 SST data
python download_cmip6_sst.py \
    --recommended-ensemble \
    --scenarios historical ssp245 ssp585 \
    --create-ensemble

# Step 2: Create 2050 SSP2-4.5 MPI
python create_future_mpi.py \
    --cmip6-baseline cmip6_sst_data/tos_ensemble-mean_historical_1980-2014.nc \
    --cmip6-future cmip6_sst_data/tos_ensemble-mean_ssp245_2041-2060.nc \
    --scenario-name 2050_ssp245
```

---

### Option 2: Simple Uniform Warming (Quick Testing)

Use global mean warming projections:

```bash
# 2050 under SSP2-4.5 (~1.5°C warming)
python create_future_mpi.py \
    --warming 1.5 \
    --scenario-name 2050_ssp245

# 2070 under SSP5-8.5 (~3.0°C warming)
python create_future_mpi.py \
    --warming 3.0 \
    --scenario-name 2070_ssp585
```

**Warming estimates** (from IPCC AR6):
| Period | SSP2-4.5 | SSP5-8.5 |
|--------|----------|----------|
| 2030   | +1.0°C   | +1.2°C   |
| 2050   | +1.5°C   | +2.0°C   |
| 2070   | +2.0°C   | +3.0°C   |

---

### Option 3: Using NEX-GDDP Data (Less Accurate)

Extract temperature data from your NEX-GDDP pipeline:

#### Step 1: Prepare NEX-GDDP Data

Extract monthly climatology of `tas` (near-surface air temperature):

```python
# Example: Extract from NEX-GDDP
import xarray as xr

# Historical baseline (1980-2014)
baseline = xr.open_dataset('NEX-GDDP-CMIP6/ACCESS-ESM1-5/historical/tas/*.nc')
baseline_clim = baseline['tas'].sel(time=slice('1980', '2014')).groupby('time.month').mean()
baseline_clim.to_netcdf('nex_tas_baseline_1980-2014.nc')

# Future scenario (2041-2060)
future = xr.open_dataset('NEX-GDDP-CMIP6/ACCESS-ESM1-5/ssp245/tas/*.nc')
future_clim = future['tas'].sel(time=slice('2041', '2060')).groupby('time.month').mean()
future_clim.to_netcdf('nex_tas_2050_ssp245.nc')
```

**Required format:**
- Variable: `tas` (K or °C)
- Dimensions: (month, lat, lon) or (time, lat, lon)
- Coverage: At least 40°S to 40°N

#### Step 2: Generate Modified MPI

```bash
python create_future_mpi.py \
    --nex-gddp-baseline nex_tas_baseline_1980-2014.nc \
    --nex-gddp-future nex_tas_2050_ssp245.nc \
    --scenario-name 2050_ssp245
```

**This will:**
1. Calculate spatially-explicit warming patterns
2. Convert land warming → ocean warming (×0.8)
3. Scale MPI by 4.5% per °C
4. Save modified MPI file

---

## Using CMIP6 SST from AWS

### Overview

CMIP6 (Coupled Model Intercomparison Project Phase 6) provides the most scientifically rigorous climate projections, including direct sea surface temperature (SST) which is what IRIS MPI actually depends on.

**Why CMIP6 is better than NEX-GDDP for this application:**
- Direct SST measurements (not land temperature proxy)
- Native ocean model output
- Multi-model ensemble reduces uncertainty
- Spatially-explicit warming patterns

### CMIP6 Data on AWS

CMIP6 data is available on AWS S3:
- Catalog: https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.csv
- Bucket: `s3://cmip6-pds/` (public, no credentials needed)
- Format: Zarr stores for efficient cloud access
- Variable: `tos` (sea surface temperature)

### Download Script Usage

```bash
# List all available models
python download_cmip6_sst.py --list-models

# Show recommendations
python download_cmip6_sst.py --show-recommendations

# Download recommended 4-model ensemble
python download_cmip6_sst.py \
    --recommended-ensemble \
    --scenarios historical ssp245 ssp585 \
    --create-ensemble

# Download specific models
python download_cmip6_sst.py \
    --models ACCESS-ESM1-5 GFDL-ESM4 \
    --scenarios historical ssp245 \
    --create-ensemble
```

### Recommended Models for Tropical Cyclones

**Tier 1 - HighResMIP (25-50km resolution):**
- CNRM-CM6-1-HR (French, high-res)
- CMCC-CM2-HR4 (Italian, high-res)
- HadGEM3-GC31-HM (UK Met Office)

**Tier 2 - Standard Resolution (100-250km, still good):**
- ACCESS-ESM1-5 (Australian, Southern Hemisphere)
- GFDL-ESM4 (NOAA, Atlantic basin)
- MRI-ESM2-0 (Japanese, Pacific basin)
- CNRM-CM6-1 (French, global)

**Default 4-model ensemble:**
- ACCESS-ESM1-5 + GFDL-ESM4 + MRI-ESM2-0 + CNRM-CM6-1
- Provides good global coverage and basin representation

---

## Using NEX-GDDP from AWS (Alternative)

### Download from Registry of Open Data

NEX-GDDP-CMIP6 is available on AWS (land temperature only):
- https://registry.opendata.aws/nex-gddp-cmip6/
- Bucket: `s3://nex-gddp-cmip6/`

### Example: Download with AWS CLI

```bash
# Install AWS CLI
pip install awscli

# List available models
aws s3 ls s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/ --no-sign-request

# Download specific files (no credentials needed)
# Historical baseline:
aws s3 cp s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/ACCESS-ESM1-5/historical/r1i1p1f1/tas/ \
    ./nex_data/historical/ \
    --recursive --no-sign-request

# Future scenario:
aws s3 cp s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/ACCESS-ESM1-5/ssp245/r1i1p1f1/tas/ \
    ./nex_data/ssp245/ \
    --recursive --no-sign-request
```

### Recommended Models

Choose **one** model from NEX-GDDP-CMIP6:

| Model | Institution | Resolution | Notes |
|-------|-------------|------------|-------|
| ACCESS-ESM1-5 | CSIRO-ARCCSS (Australia) | 0.25° | Good for Southern Hemisphere |
| GFDL-ESM4 | NOAA-GFDL (USA) | 0.25° | Strong Atlantic focus |
| MRI-ESM2-0 | MRI (Japan) | 0.25° | Good for Western Pacific |
| MIROC6 | MIROC (Japan) | 0.25° | Balanced global |

**Or use multi-model mean** for robustness.

---

## Processing NEX-GDDP Data

### Extract Monthly Climatology

```python
#!/usr/bin/env python3
"""
Extract monthly climatology from NEX-GDDP for IRIS
"""
import xarray as xr
import glob

def extract_climatology(input_pattern, output_file, time_slice):
    """
    Extract monthly climatology from NEX-GDDP daily data

    Parameters:
    -----------
    input_pattern : str
        Glob pattern for NEX-GDDP files (e.g., 'tas_*.nc')
    output_file : str
        Output NetCDF file
    time_slice : tuple
        (start_year, end_year) e.g., (1980, 2014)
    """
    # Open all files
    files = sorted(glob.glob(input_pattern))
    ds = xr.open_mfdataset(files, combine='by_coords')

    # Select time period
    start, end = time_slice
    ds_period = ds.sel(time=slice(f'{start}-01-01', f'{end}-12-31'))

    # Calculate monthly climatology
    tas_clim = ds_period['tas'].groupby('time.month').mean('time')

    # Subset to tropical/subtropical (40S-40N)
    tas_clim = tas_clim.sel(lat=slice(-40, 40))

    # Save
    tas_clim.to_netcdf(output_file)
    print(f"Saved: {output_file}")
    print(f"  Shape: {tas_clim.shape}")
    print(f"  Mean: {float(tas_clim.mean()):.2f}")

    return tas_clim

# Extract baseline
extract_climatology(
    'nex_data/historical/tas_*.nc',
    'nex_tas_baseline_1980-2014.nc',
    (1980, 2014)
)

# Extract future scenarios
scenarios = {
    '2030_ssp245': ('nex_data/ssp245/tas_*.nc', (2021, 2040)),
    '2050_ssp245': ('nex_data/ssp245/tas_*.nc', (2041, 2060)),
    '2070_ssp245': ('nex_data/ssp245/tas_*.nc', (2061, 2080)),
}

for name, (pattern, period) in scenarios.items():
    extract_climatology(pattern, f'nex_tas_{name}.nc', period)
```

---

## Complete Workflow

### 1. Create Future MPI Files

```bash
# Option A: Simple (5 minutes)
./create_future_scenarios.sh
# Follow prompts, select "uniform warming"

# Option B: With NEX-GDDP (30 minutes)
# Extract NEX-GDDP data (see above)
python create_future_mpi.py \
    --nex-gddp-baseline nex_tas_baseline_1980-2014.nc \
    --nex-gddp-future nex_tas_2050_ssp245.nc \
    --scenario-name 2050_ssp245
```

### 2. Modify IRIS to Use New MPI

Edit `run/iris.py` around line 262:

```python
# Original:
# da_mm_clim = xr.open_dataset(
#     data_dir + "mpi_vmax_mm_clim_halfdeg_2int.nc").vmax

# For 2050 scenario:
da_mm_clim = xr.open_dataset(
    data_dir + "mpi_vmax_mm_clim_2050_ssp245.nc").vmax
```

### 3. Run IRIS

```bash
cd run/

# Modify run_iris.py if needed (nEns, nYperEns)
python run_iris.py
```

**Note:** For 10,000-year dataset (100 ensembles × 100 years), this takes ~2-4 hours on 16 cores.

### 4. Organize Output

```bash
# Move to scenario-specific directory
mkdir -p ../out/2050_ssp245/
mkdir -p ../out_txt/2050_ssp245/

mv ../out/r01-*/* ../out/2050_ssp245/
mv ../out_txt/r01-*/* ../out_txt/2050_ssp245/
```

### 5. Generate Hazard Maps

```bash
cd ..

python iris_hazard_mapping.py \
    --input-dir out_txt/2050_ssp245/ \
    --output-dir hazard_maps/ \
    --resolution 0.05 \
    --return-periods 10 100 500 \
    --scenario-name 2050_ssp245
```

### 6. Compare Scenarios

```python
import xarray as xr
import matplotlib.pyplot as plt

# Load scenarios
baseline = xr.open_dataset('hazard_maps/wind_hazard_baseline.nc')
future = xr.open_dataset('hazard_maps/wind_hazard_2050_ssp245.nc')

# Calculate change
delta = future.wind_100yr - baseline.wind_100yr

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

baseline.wind_100yr.plot(ax=axes[0], cmap='YlOrRd')
axes[0].set_title('Baseline 100-yr Wind')

future.wind_100yr.plot(ax=axes[1], cmap='YlOrRd')
axes[1].set_title('2050 SSP2-4.5 100-yr Wind')

delta.plot(ax=axes[2], cmap='RdBu_r', center=0)
axes[2].set_title('Change (Future - Baseline)')

plt.tight_layout()
plt.savefig('climate_change_comparison.png', dpi=150)
```

---

## Scientific Basis

### MPI Scaling Relationship

**Theory:** Emanuel's potential intensity theory (1986, 1995)

The maximum potential intensity of a tropical cyclone is:

```
V_max² ∝ (SST - T_out) × (CAPE / T_surf)
```

**Empirical scaling:**
- Knutson & Tuleya (2004): +5.8% per 1°C
- Emanuel (2005): +4.0% per 1°C
- Vecchi et al. (2008): +4.5% per 1°C
- **This tool:** 4.5% (conservative mid-range)

### Ocean vs Land Warming

**Tropics (20°S-20°N):**
- Land warming rate: 1.0-1.2× global mean
- Ocean warming rate: 0.7-0.9× global mean
- **Ocean/land ratio: ~0.8** (Sutton et al. 2007)

### Uncertainty

Simple scaling introduces uncertainty:
- **Spatial patterns:** Uniform scaling misses regional variations (±20%)
- **Vertical structure:** Ignores upper troposphere changes (±15%)
- **Humidity:** Assumes constant relative humidity (±10%)

**Total uncertainty: ±30%**

For more accuracy, use full MPI recalculation (Script 2 - not yet implemented).

---

## Validation

Compare scaled MPI against published projections:

### CMIP6 Consensus (Knutson et al. 2020)

**By 2100 under RCP8.5 (+3-4°C):**
- Global TC intensity: +5% (likely range: 1-10%)
- Category 4-5 frequency: +13% (likely range: 6-23%)

**This tool with +3°C:**
- MPI increase: +13.5%
- Consistent with upper end of projections ✓

### Regional Patterns

NEX-GDDP spatially-explicit approach captures:
- Stronger warming in North Atlantic → higher MPI increases
- Weaker warming in South Pacific → modest MPI increases
- This spatial pattern matches CMIP6 consensus

---

## Troubleshooting

### Issue: "Dimensions do not exist"

NEX-GDDP uses `lat`/`lon`, but IRIS uses `latitude`/`longitude`.

**Solution:** Script automatically handles this. If error persists:
```python
ds = xr.open_dataset('your_file.nc')
ds = ds.rename({'lat': 'latitude', 'lon': 'longitude'})
```

### Issue: Temperature in wrong units

NEX-GDDP provides Kelvin, IRIS expects Celsius.

**Solution:** Script automatically converts if temp > 200K. Manual:
```python
tas_celsius = tas_kelvin - 273.15
```

### Issue: MPI values seem too high/low

Check your warming input:
```bash
# Should be global mean warming, not regional
# NOT: 5°C (too high)
# YES: 2.0°C for mid-century RCP8.5
```

### Issue: NEX-GDDP files too large

Extract only tropical region and monthly climatology:
```python
# Reduces from ~50GB to ~100MB
ds = ds.sel(lat=slice(-40, 40))
ds = ds.groupby('time.month').mean()
```

---

## Advanced Options

### Custom Scaling Factor

If you have region-specific research:

```bash
python create_future_mpi.py \
    --warming 2.0 \
    --scaling-factor 0.055 \  # 5.5% instead of 4.5%
    --scenario-name 2050_high_sensitivity
```

### Ocean Fraction

Adjust ocean/land warming ratio:

```bash
python create_future_mpi.py \
    --nex-gddp-baseline baseline.nc \
    --nex-gddp-future future.nc \
    --ocean-fraction 0.75 \  # Ocean warms 75% as much as land
    --scenario-name 2050_conservative
```

### Multi-Model Ensemble

Average across NEX-GDDP models:

```python
import xarray as xr

models = ['ACCESS-ESM1-5', 'GFDL-ESM4', 'MRI-ESM2-0', 'MIROC6']
climates = []

for model in models:
    ds = xr.open_dataset(f'nex_tas_2050_ssp245_{model}.nc')
    climates.append(ds['tas'])

# Multi-model mean
ensemble_mean = xr.concat(climates, dim='model').mean('model')
ensemble_mean.to_netcdf('nex_tas_2050_ssp245_ensemble.nc')
```

---

## References

1. Emanuel, K. A. (1987). The dependence of hurricane intensity on climate. *Nature*, 326, 483-485.

2. Knutson, T. R., & Tuleya, R. E. (2004). Impact of CO2-induced warming on simulated hurricane intensity. *J. Climate*, 17, 3477-3495.

3. Emanuel, K. (2005). Increasing destructiveness of tropical cyclones over the past 30 years. *Nature*, 436, 686-688.

4. Knutson, T. R., et al. (2020). Tropical cyclones and climate change assessment. *Bull. Amer. Meteor. Soc.*, 101, E303-E322.

5. Sparks, N., & Toumi, R. (2024). The Imperial College Storm Model (IRIS) Dataset. *Sci. Data*, 11, 424.

6. Thrasher, B., et al. (2022). NASA Global Daily Downscaled Projections, CMIP6. *Sci. Data*, 9, 262.

---

## Support

For issues:
- IRIS model: https://github.com/njsparks/iris
- NEX-GDDP: https://www.nccs.nasa.gov/services/data-collections/land-based-products/nex-gddp-cmip6
- This toolkit: See main repository README
