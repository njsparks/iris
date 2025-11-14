#!/bin/bash
# Helper script to create multiple future climate scenarios
# Requires NEX-GDDP tas (temperature) data

set -e

echo "========================================="
echo "IRIS Future Climate Scenario Generator"
echo "========================================="
echo ""

# Configuration
BASELINE_MPI="rundata/mpi_vmax_mm_clim_halfdeg_2int.nc"
OUTPUT_DIR="rundata/"

# Check if baseline MPI exists
if [ ! -f "$BASELINE_MPI" ]; then
    echo "ERROR: Baseline MPI file not found: $BASELINE_MPI"
    exit 1
fi

echo "This script will generate MPI files for future climate scenarios."
echo "You need NEX-GDDP tas (near-surface air temperature) data."
echo ""
echo "Required format:"
echo "  - NetCDF with 'tas' variable"
echo "  - Monthly climatology (12 months) or full time series"
echo "  - Coverage: tropical/subtropical regions"
echo ""

# ===========================================
# OPTION 1: Simple uniform warming
# ===========================================
echo "========================================="
echo "OPTION 1: Simple Uniform Warming"
echo "========================================="
echo ""
echo "This uses uniform warming across all regions."
echo "Based on IPCC projections:"
echo "  SSP2-4.5: ~1.5°C by 2050, ~2.0°C by 2070"
echo "  SSP5-8.5: ~2.0°C by 2050, ~3.0°C by 2070"
echo ""

read -p "Create scenarios with uniform warming? (y/n): " create_uniform

if [ "$create_uniform" == "y" ]; then
    echo ""
    echo "Creating 2030 scenarios..."
    python3 create_future_mpi.py \
        --warming 1.0 \
        --scenario-name 2030_ssp245 \
        --output-dir $OUTPUT_DIR

    python3 create_future_mpi.py \
        --warming 1.2 \
        --scenario-name 2030_ssp585 \
        --output-dir $OUTPUT_DIR

    echo ""
    echo "Creating 2050 scenarios..."
    python3 create_future_mpi.py \
        --warming 1.5 \
        --scenario-name 2050_ssp245 \
        --output-dir $OUTPUT_DIR

    python3 create_future_mpi.py \
        --warming 2.0 \
        --scenario-name 2050_ssp585 \
        --output-dir $OUTPUT_DIR

    echo ""
    echo "Creating 2070 scenarios..."
    python3 create_future_mpi.py \
        --warming 2.0 \
        --scenario-name 2070_ssp245 \
        --output-dir $OUTPUT_DIR

    python3 create_future_mpi.py \
        --warming 3.0 \
        --scenario-name 2070_ssp585 \
        --output-dir $OUTPUT_DIR

    echo ""
    echo "✓ Uniform warming scenarios created!"
fi

# ===========================================
# OPTION 2: NEX-GDDP data
# ===========================================
echo ""
echo "========================================="
echo "OPTION 2: Using NEX-GDDP Data"
echo "========================================="
echo ""
echo "This uses spatially-explicit warming from NEX-GDDP."
echo "More accurate but requires NEX-GDDP tas data."
echo ""

read -p "Do you have NEX-GDDP data? (y/n): " have_nexgddp

if [ "$have_nexgddp" == "y" ]; then
    echo ""
    echo "Please provide paths to your NEX-GDDP tas files:"
    echo ""

    read -p "Baseline file (1980-2014): " baseline_file

    if [ ! -f "$baseline_file" ]; then
        echo "ERROR: Baseline file not found: $baseline_file"
        exit 1
    fi

    # Process each future scenario
    for scenario in "2030_ssp245" "2030_ssp585" "2050_ssp245" "2050_ssp585" "2070_ssp245" "2070_ssp585"; do
        echo ""
        read -p "Future file for $scenario (or 'skip'): " future_file

        if [ "$future_file" != "skip" ] && [ -f "$future_file" ]; then
            echo "Creating $scenario..."
            python3 create_future_mpi.py \
                --nex-gddp-baseline $baseline_file \
                --nex-gddp-future $future_file \
                --scenario-name $scenario \
                --output-dir $OUTPUT_DIR
            echo "✓ $scenario created"
        else
            echo "Skipping $scenario"
        fi
    done
fi

# ===========================================
# Summary
# ===========================================
echo ""
echo "========================================="
echo "Summary"
echo "========================================="
echo ""
echo "Generated MPI files in: $OUTPUT_DIR"
ls -lh $OUTPUT_DIR/mpi_vmax_mm_clim_*.nc 2>/dev/null | tail -10 || echo "No new files created"
echo ""
echo "Next steps:"
echo ""
echo "1. For each scenario, modify iris.py to use the new MPI:"
echo "   # Around line 262-263, change:"
echo "   da_mm_clim = xr.open_dataset("
echo "       data_dir + 'mpi_vmax_mm_clim_2050_ssp245.nc').vmax"
echo ""
echo "2. Run IRIS:"
echo "   cd run/"
echo "   python run_iris.py"
echo ""
echo "3. Move output to scenario-specific directory:"
echo "   mv ../out/r01-* ../out/2050_ssp245/"
echo "   mv ../out_txt/r01-* ../out_txt/2050_ssp245/"
echo ""
echo "4. Generate hazard maps:"
echo "   python iris_hazard_mapping.py \\"
echo "       --input-dir out_txt/2050_ssp245/ \\"
echo "       --scenario-name 2050_ssp245"
echo ""
echo "========================================="
