# IRIS Climate Risk Toolkit

**Imperial College Storm Model (IRIS) + CMIP6 Climate Scenarios**

Complete toolkit for tropical cyclone climate risk analysis using IRIS with CMIP6 climate projections.

[![Production Ready](https://img.shields.io/badge/status-production%20ready-brightgreen)]() [![Tests Passed](https://img.shields.io/badge/tests-7%2F7%20passed-brightgreen)]()

---

## What's New: Climate Risk Extension

This repository extends the original IRIS model with tools for **climate change risk assessment**:

- ✅ **CMIP6 Integration**: Download SST projections from AWS S3 (no credentials needed)
- ✅ **Future Climate MPI**: Generate MPI files for 2030/2050/2070 scenarios
- ✅ **Probabilistic Hazard Maps**: 10yr, 100yr, 500yr return periods
- ✅ **Automated Workflow**: One-command climate scenario generation
- ✅ **Validated**: End-to-end tested with real CMIP6 data

## Quick Start

```bash
# Complete climate scenario workflow
./workflows/run_cmip6_ensemble.sh
```

Or run individual tools:

```bash
# 1. Download CMIP6 SST data
python tools/download_cmip6_sst.py --recommended-ensemble

# 2. Generate future climate MPI
python tools/create_future_mpi.py \
    --cmip6-baseline cmip6_sst_data/tos_ensemble-mean_historical_1980-2014.nc \
    --cmip6-future cmip6_sst_data/tos_ensemble-mean_ssp245_2041-2060.nc \
    --scenario-name 2050_ssp245

# 3. Run IRIS (use scenario MPI)
cd run/ && python run_iris.py

# 4. Create hazard maps
python tools/iris_hazard_mapping.py \
    --input-dir out_txt/2050_ssp245/ \
    --scenario-name 2050_ssp245
```

## Repository Structure

```
Cyclone-IRIS/
├── docs/                          # Documentation
│   ├── CMIP6_ENSEMBLE_GUIDE.md   # Complete workflow guide
│   ├── HAZARD_MAPPING_README.md  # Hazard mapping docs
│   └── TEST_VALIDATION_REPORT.md # Test results
│
├── tools/                         # Climate risk tools
│   ├── download_cmip6_sst.py     # CMIP6 data downloader
│   ├── create_future_mpi.py      # MPI generator
│   ├── iris_hazard_mapping.py    # Hazard map creator
│   └── iris_track_visualization.py # Track visualizer
│
├── workflows/                     # Automation scripts
│   └── run_cmip6_ensemble.sh     # Complete workflow
│
├── examples/                      # Example scripts
│   └── visualize_brisbane.py     # Brisbane example
│
├── run/                           # IRIS model (original)
├── rundata/                       # IRIS data (original)
├── out/                           # IRIS outputs (numpy)
└── out_txt/                       # IRIS outputs (text)
```

## Installation

```bash
# Clone repository
git clone https://github.com/njsparks/iris.git
cd iris

# Install Python dependencies
pip install numpy xarray scipy netcdf4 matplotlib cartopy
pip install -r requirements_hazard.txt  # For climate tools
```

## Documentation

📖 **[Complete CMIP6 Ensemble Guide](docs/CMIP6_ENSEMBLE_GUIDE.md)** - Full workflow documentation
📖 **[Hazard Mapping README](docs/HAZARD_MAPPING_README.md)** - Hazard mapping details
📖 **[Test Validation Report](docs/TEST_VALIDATION_REPORT.md)** - End-to-end test results (7/7 passed)

## Scientific Methodology

### MPI Scaling for Future Climate

Based on Emanuel (1987):
- **MPI ~ 4.5% per 1°C SST warming**
- Uses CMIP6 sea surface temperature projections
- 4-model ensemble: ACCESS-ESM1-5, GFDL-ESM4, MRI-ESM2-0, CNRM-CM6-1

**Validation:**
- +2.0°C uniform → +9.0% MPI ✓ (expected: 9.0%)
- +0.84°C CMIP6 → +3.9% MPI ✓ (expected: 3.78%)

### Hazard Mapping

1. **Wind fields**: Rankine vortex model
2. **Gridding**: Great circle distance
3. **Statistics**: GEV distribution for return periods
4. **Output**: NetCDF + GeoTIFF

## Climate Scenarios

**Time Periods:**
- 2030 (2021-2040)
- 2050 (2041-2060)
- 2070 (2061-2080)

**Pathways:**
- SSP2-4.5 (Intermediate, ~2.5°C by 2100)
- SSP5-8.5 (High emissions, ~4.5°C by 2100)

## Performance

| Step | Time | Notes |
|------|------|-------|
| CMIP6 Download | 15-30 min | One-time, ~4 GB |
| MPI Generation | 1-2 min | Per scenario |
| IRIS Simulation | 2-4 hours | Per scenario, 16 cores |
| Hazard Mapping | 10-30 min | Per scenario |

**Total for 6 scenarios**: ~15-30 hours (mostly IRIS runtime)

---

## Original IRIS Model

This is IRIS (v0.1), the Imperial College Storm Model. For a detailed description and analysis, see [Sparks & Toumi (2024)](https://www.nature.com/articles/s41597-024-03250-y).

The 10,000 year global synthetic dataset is available at: https://doi.org/10.6084/m9.figshare.c.6724251.v1

### Running IRIS

```bash
cd run/
python run_iris.py
```

Produces 100-year global output in:
- `out/` - numpy format
- `out_txt/` - text format

## Citation

**IRIS Model:**
```
Sparks, N., & Toumi, R. (2024). The Imperial College Storm Model (IRIS) Dataset.
Scientific Data, 11, 424. https://doi.org/10.1038/s41597-024-03250-y
```

**CMIP6:**
```
Eyring, V., et al. (2016). Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6).
Geoscientific Model Development, 9, 1937-1958.
```

**MPI Theory:**
```
Emanuel, K. A. (1987). The dependence of hurricane intensity on climate.
Nature, 326, 483-485.
```

## License

See LICENSE file.

## Support

- **IRIS Issues**: https://github.com/njsparks/iris
- **Climate Toolkit**: See repository issues
- **CMIP6 Data**: https://pcmdi.llnl.gov/CMIP6/

---

**Status**: ✅ Production Ready | **Tests**: 7/7 Passed | **Last Updated**: 2025-11-14
