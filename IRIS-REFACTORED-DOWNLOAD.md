# IRIS Refactored - Download Instructions

The refactored IRIS repository has been split into 3 packages (all under 25MB):

## Download These Files

1. **IRIS-refactored-part1-code.tar.gz** (227 KB)
   - All Python code with bug fixes
   - Documentation
   - Shapefile data (gshhs_l_ibtracs)

2. **IRIS-refactored-part2-data-small.tar.gz** (15 MB)
   - era5_msl_mm_clim_mean.nc
   - era5_uv500_mm_clim_mean_1deg.nc
   - parent_tracks_IBTrACS.npy
   - waterfraction_rad3deg_res1deg.nc

3. **IRIS-refactored-part3-data-large.tar.gz** (12 MB)
   - mpi_vmax_mm_clim_halfdeg_2int.nc

## How to Extract and Combine

After downloading all 3 files to your local machine:

```bash
# Create a new directory
mkdir IRIS-refactored
cd IRIS-refactored

# Extract all parts (they will merge automatically)
tar -xzf ../IRIS-refactored-part1-code.tar.gz
tar -xzf ../IRIS-refactored-part2-data-small.tar.gz
tar -xzf ../IRIS-refactored-part3-data-large.tar.gz

# Initialize git if needed (already has .git in part1)
# The repository is ready with all commits

# Verify all files are present
ls -la run/
ls -la rundata/
```

## Push to GitHub

```bash
cd IRIS-refactored

# Add your remote
git remote add origin https://github.com/Senscity/IRIS-Refactored-.git

# Rename branch to main if desired
git branch -M main

# Push to GitHub
git push -u origin main
```

## What's Included

**Critical Bug Fixes:**
1. iris.py:83 - Parent track counter fix (i=+1 → i+=1)
2. iris.py:366-367 - Random perturbation fix (independent arrays)
3. iris.py:122 - PEP 8 compliance (== None → is None)

**Complete Repository Structure:**
- run/ - All Python code
- rundata/ - All required climate and track data
- Documentation (README, REFACTORING_SUMMARY, SETUP_INSTRUCTIONS)
- Clean git history with 1 commit
