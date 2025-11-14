#!/bin/bash
# IRIS Climate Risk Scenario Runner
# Generates return period maps for baseline and future climate scenarios

set -e  # Exit on error

echo "========================================="
echo "IRIS Climate Risk Analysis"
echo "Return Period Maps: 10yr, 100yr, 500yr"
echo "========================================="
echo ""

# Configuration
RESOLUTION=0.05  # degrees (approx 5km)
GUST_FACTOR=1.0  # 1.0 = sustained winds, 1.35 = 0.2s gust
RETURN_PERIODS="10 100 500"

# Check if input data exists
if [ ! -d "out_txt/r01-10e-10y" ]; then
    echo "ERROR: Input data not found at out_txt/r01-10e-10y/"
    echo "Please ensure IRIS has been run and output files exist."
    exit 1
fi

# Create output directories
mkdir -p hazard_maps
mkdir -p visualizations

echo "Configuration:"
echo "  Resolution: ${RESOLUTION}°"
echo "  Gust factor: ${GUST_FACTOR}"
echo "  Return periods: ${RETURN_PERIODS} years"
echo ""

# ===========================================
# BASELINE (Current Climate)
# ===========================================
echo "========================================="
echo "Processing BASELINE scenario"
echo "========================================="

python iris_hazard_mapping.py \
    --input-dir out_txt/r01-10e-10y/ \
    --output-dir hazard_maps/ \
    --resolution ${RESOLUTION} \
    --return-periods ${RETURN_PERIODS} \
    --gust-factor ${GUST_FACTOR} \
    --scenario-name baseline

echo ""
echo "Creating track visualizations for BASELINE..."
python iris_track_visualization.py \
    --input-dir out_txt/r01-10e-10y/ \
    --output-dir visualizations/ \
    --scenario-name baseline \
    --max-tracks 500

echo ""
echo "✓ BASELINE scenario complete"
echo ""

# ===========================================
# FUTURE CLIMATE SCENARIOS
# ===========================================
echo "========================================="
echo "FUTURE CLIMATE SCENARIOS"
echo "========================================="
echo ""
echo "NOTE: To process future climate scenarios (2030, 2050, 2070):"
echo "  1. Modify IRIS input parameters:"
echo "     - Update MPI (Maximum Potential Intensity) based on SST projections"
echo "     - Adjust steering winds if applicable"
echo "  2. Re-run IRIS to generate future synthetic datasets"
echo "  3. Process each scenario:"
echo ""
echo "Example for 2050 RCP 8.5:"
echo "  python iris_hazard_mapping.py \\"
echo "      --input-dir out_txt/2050_rcp85/ \\"
echo "      --output-dir hazard_maps/ \\"
echo "      --resolution ${RESOLUTION} \\"
echo "      --return-periods ${RETURN_PERIODS} \\"
echo "      --scenario-name 2050_rcp85"
echo ""

# If future scenario directories exist, process them
for SCENARIO in 2030 2050 2070; do
    SCENARIO_DIR="out_txt/${SCENARIO}"

    if [ -d "${SCENARIO_DIR}" ]; then
        echo "========================================="
        echo "Processing ${SCENARIO} scenario"
        echo "========================================="

        python iris_hazard_mapping.py \
            --input-dir ${SCENARIO_DIR}/ \
            --output-dir hazard_maps/ \
            --resolution ${RESOLUTION} \
            --return-periods ${RETURN_PERIODS} \
            --gust-factor ${GUST_FACTOR} \
            --scenario-name ${SCENARIO}

        python iris_track_visualization.py \
            --input-dir ${SCENARIO_DIR}/ \
            --output-dir visualizations/ \
            --scenario-name ${SCENARIO} \
            --max-tracks 500

        echo "✓ ${SCENARIO} scenario complete"
        echo ""
    fi
done

echo "========================================="
echo "ALL SCENARIOS COMPLETE"
echo "========================================="
echo ""
echo "Output files:"
echo "  Hazard maps: hazard_maps/"
echo "    - wind_hazard_baseline_10yr.tif"
echo "    - wind_hazard_baseline_100yr.tif"
echo "    - wind_hazard_baseline_500yr.tif"
echo "    - wind_hazard_baseline.nc (all return periods)"
echo ""
echo "  Visualizations: visualizations/"
echo "    - track_density_baseline.png"
echo "    - tracks_by_intensity_baseline.png"
echo "    - intensity_histogram_baseline.png"
echo "    - basin_statistics_baseline.png"
echo ""
echo "Next steps:"
echo "  1. View GeoTIFF files in QGIS or ArcGIS"
echo "  2. Compare baseline vs. future scenarios"
echo "  3. Calculate climate change deltas"
echo ""
