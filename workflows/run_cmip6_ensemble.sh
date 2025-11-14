#!/bin/bash
# Complete CMIP6 ensemble workflow for IRIS climate scenarios
# Downloads CMIP6 SST, creates ensembles, generates MPI files, and produces hazard maps

set -e

echo "========================================="
echo "IRIS CMIP6 Ensemble Workflow"
echo "========================================="
echo ""

# Configuration
CMIP6_DATA_DIR="cmip6_sst_data"
MPI_OUTPUT_DIR="rundata"
BASELINE_PERIOD="1980-2014"
SCENARIOS=("ssp245" "ssp585")
TIME_SLICES=("2030:2021-2040" "2050:2041-2060" "2070:2061-2080")

# Recommended 4-model ensemble for tropical cyclones
MODELS=("ACCESS-ESM1-5" "GFDL-ESM4" "MRI-ESM2-0" "CNRM-CM6-1")

echo "This script will:"
echo "  1. Download CMIP6 SST data from AWS S3"
echo "  2. Create multi-model ensemble means"
echo "  3. Generate MPI files for each scenario"
echo "  4. (Optional) Run IRIS for each scenario"
echo "  5. (Optional) Create hazard maps"
echo ""
echo "Configuration:"
echo "  Models: ${MODELS[@]}"
echo "  Scenarios: ${SCENARIOS[@]}"
echo "  Time slices: 2030, 2050, 2070"
echo "  Baseline: $BASELINE_PERIOD"
echo ""

# ===========================================
# Step 1: Download CMIP6 data
# ===========================================
echo "========================================="
echo "Step 1: Download CMIP6 SST Data"
echo "========================================="
echo ""

read -p "Download CMIP6 data? (y/n/skip if already downloaded): " download_cmip6

if [ "$download_cmip6" == "y" ]; then
    echo ""
    echo "Downloading recommended 4-model ensemble..."
    echo "This will download ~2-4 GB of data from AWS S3 (no credentials needed)"
    echo ""

    # Check if s3fs is installed
    if ! python3 -c "import s3fs" 2>/dev/null; then
        echo "Installing s3fs..."
        pip install -q s3fs
    fi

    # Download ensemble
    python3 tools/download_cmip6_sst.py \
        --models "${MODELS[@]}" \
        --scenarios historical "${SCENARIOS[@]}" \
        --historical-period 1980 2014 \
        --future-periods 2021-2040 2041-2060 2061-2080 \
        --output-dir "$CMIP6_DATA_DIR" \
        --create-ensemble

    echo ""
    echo "✓ CMIP6 data downloaded to $CMIP6_DATA_DIR/"

elif [ "$download_cmip6" == "skip" ]; then
    echo "Skipping download (assuming data already exists)"
else
    echo "Download cancelled. Exiting."
    exit 0
fi

echo ""

# ===========================================
# Step 2: Generate MPI files for each scenario
# ===========================================
echo "========================================="
echo "Step 2: Generate Future MPI Files"
echo "========================================="
echo ""

read -p "Generate MPI files for all scenarios? (y/n): " generate_mpi

if [ "$generate_mpi" == "y" ]; then

    # Baseline file
    BASELINE_FILE="$CMIP6_DATA_DIR/tos_ensemble-mean_historical_${BASELINE_PERIOD}.nc"

    if [ ! -f "$BASELINE_FILE" ]; then
        echo "ERROR: Baseline ensemble file not found: $BASELINE_FILE"
        exit 1
    fi

    echo "Using baseline: $BASELINE_FILE"
    echo ""

    # Generate MPI for each scenario
    for scenario in "${SCENARIOS[@]}"; do
        for time_slice in "${TIME_SLICES[@]}"; do
            # Parse time slice
            year=$(echo $time_slice | cut -d: -f1)
            period=$(echo $time_slice | cut -d: -f2)

            scenario_name="${year}_${scenario}"
            future_file="$CMIP6_DATA_DIR/tos_ensemble-mean_${scenario}_${period}.nc"

            if [ ! -f "$future_file" ]; then
                echo "⚠ Skipping $scenario_name (file not found: $future_file)"
                continue
            fi

            echo "Creating $scenario_name..."
            python3 tools/create_future_mpi.py \
                --cmip6-baseline "$BASELINE_FILE" \
                --cmip6-future "$future_file" \
                --scenario-name "$scenario_name" \
                --output-dir "$MPI_OUTPUT_DIR"

            echo ""
        done
    done

    echo "✓ All MPI files created in $MPI_OUTPUT_DIR/"
fi

echo ""

# ===========================================
# Step 3: Run IRIS (optional)
# ===========================================
echo "========================================="
echo "Step 3: Run IRIS for Each Scenario"
echo "========================================="
echo ""
echo "This step runs IRIS to generate synthetic tropical cyclone tracks"
echo "for each climate scenario. This is computationally intensive:"
echo ""
echo "  - ~2-4 hours per scenario (100 ensembles × 100 years)"
echo "  - Requires ~16 CPU cores for parallelization"
echo "  - Generates ~5-10 GB per scenario"
echo ""

read -p "Run IRIS for all scenarios? (y/n): " run_iris

if [ "$run_iris" == "y" ]; then

    # List all generated MPI files
    MPI_FILES=$(ls $MPI_OUTPUT_DIR/mpi_vmax_mm_clim_20*.nc 2>/dev/null || echo "")

    if [ -z "$MPI_FILES" ]; then
        echo "ERROR: No scenario MPI files found in $MPI_OUTPUT_DIR/"
        exit 1
    fi

    echo "Found MPI files:"
    for mpi_file in $MPI_FILES; do
        scenario=$(basename $mpi_file | sed 's/mpi_vmax_mm_clim_//' | sed 's/.nc//')
        echo "  - $scenario"
    done
    echo ""

    for mpi_file in $MPI_FILES; do
        scenario=$(basename $mpi_file | sed 's/mpi_vmax_mm_clim_//' | sed 's/.nc//')

        echo "========================================"
        echo "Running IRIS for: $scenario"
        echo "========================================"
        echo ""

        # Backup original MPI
        if [ ! -f "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc.original" ]; then
            echo "Backing up original MPI..."
            cp "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc" \
               "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc.original"
        fi

        # Symlink scenario MPI as the one IRIS will use
        echo "Linking scenario MPI..."
        ln -sf "$(basename $mpi_file)" \
               "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc"

        # Run IRIS
        echo "Running IRIS (this may take 2-4 hours)..."
        cd run/
        python3 run_iris.py
        cd ..

        # Move outputs to scenario-specific directories
        echo "Organizing outputs..."
        mkdir -p "out/$scenario"
        mkdir -p "out_txt/$scenario"

        mv out/r01-*/* "out/$scenario/" 2>/dev/null || true
        mv out_txt/r01-*/* "out_txt/$scenario/" 2>/dev/null || true

        # Clean up empty directories
        rmdir out/r01-* 2>/dev/null || true
        rmdir out_txt/r01-* 2>/dev/null || true

        echo "✓ $scenario complete"
        echo ""
    done

    # Restore original MPI
    echo "Restoring original MPI..."
    cp "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc.original" \
       "$MPI_OUTPUT_DIR/mpi_vmax_mm_clim_halfdeg_2int.nc"

    echo "✓ All IRIS runs complete!"
fi

echo ""

# ===========================================
# Step 4: Create hazard maps (optional)
# ===========================================
echo "========================================="
echo "Step 4: Create Hazard Maps"
echo "========================================="
echo ""
echo "This step converts synthetic tracks to probabilistic wind hazard maps"
echo "with return periods (10-year, 100-year, 500-year)."
echo ""

read -p "Create hazard maps for all scenarios? (y/n): " create_maps

if [ "$create_maps" == "y" ]; then

    # Find all scenario directories
    SCENARIO_DIRS=$(ls -d out_txt/20* 2>/dev/null || echo "")

    if [ -z "$SCENARIO_DIRS" ]; then
        echo "ERROR: No scenario directories found in out_txt/"
        exit 1
    fi

    echo "Found scenarios:"
    for dir in $SCENARIO_DIRS; do
        scenario=$(basename $dir)
        echo "  - $scenario"
    done
    echo ""

    # Create hazard maps for each scenario
    for dir in $SCENARIO_DIRS; do
        scenario=$(basename $dir)

        echo "Creating hazard maps for: $scenario"
        python3 tools/iris_hazard_mapping.py \
            --input-dir "$dir" \
            --output-dir "hazard_maps" \
            --scenario-name "$scenario" \
            --resolution 0.1 \
            --return-periods 10 100 500

        echo ""
    done

    echo "✓ All hazard maps created in hazard_maps/"
fi

echo ""

# ===========================================
# Summary
# ===========================================
echo "========================================="
echo "Workflow Complete!"
echo "========================================="
echo ""
echo "Generated outputs:"
echo ""

# Count MPI files
mpi_count=$(ls $MPI_OUTPUT_DIR/mpi_vmax_mm_clim_20*.nc 2>/dev/null | wc -l)
echo "✓ MPI files: $mpi_count in $MPI_OUTPUT_DIR/"

# Count scenario outputs
if [ -d "out_txt" ]; then
    scenario_count=$(ls -d out_txt/20* 2>/dev/null | wc -l)
    echo "✓ IRIS scenarios: $scenario_count in out_txt/"
fi

# Count hazard maps
if [ -d "hazard_maps" ]; then
    map_count=$(ls hazard_maps/*_hazard_20*.nc 2>/dev/null | wc -l)
    echo "✓ Hazard maps: $map_count in hazard_maps/"
fi

echo ""
echo "Next steps:"
echo ""
echo "1. Compare scenarios:"
echo "   python3 -c '"
echo "   import xarray as xr"
echo "   baseline = xr.open_dataset(\"hazard_maps/wind_hazard_2030_ssp245.nc\")"
echo "   future = xr.open_dataset(\"hazard_maps/wind_hazard_2070_ssp585.nc\")"
echo "   delta = future.wind_100yr - baseline.wind_100yr"
echo "   print(f\"Mean change: {float(delta.mean()):.2f} m/s\")"
echo "   '"
echo ""
echo "2. Create visualizations:"
echo "   python3 tools/iris_track_visualization.py \\"
echo "       --input-dir out_txt/2050_ssp245/ \\"
echo "       --output-dir visualizations/"
echo ""
echo "3. Export to GeoTIFF for GIS:"
echo "   # Already done! Check hazard_maps/*.tif"
echo ""
echo "4. Regional analysis:"
echo "   # Use iris_hazard_mapping.py with --bounds option"
echo "   python3 tools/iris_hazard_mapping.py \\"
echo "       --input-dir out_txt/2050_ssp245/ \\"
echo "       --bounds 130 170 -45 -10 \\"  # Australia"
echo "       --scenario-name australia_2050_ssp245"
echo ""
echo "========================================="
