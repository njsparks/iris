#!/usr/bin/env python3
"""
IRIS Future Climate MPI Generator
Creates modified MPI files for future climate scenarios using simple scaling

Methodology:
- Uses NEX-GDDP near-surface air temperature (tas) as proxy
- Ocean warming ≈ 0.8 × land warming (tropics)
- MPI increases ~4.5% per 1°C SST warming (Emanuel 1987, Knutson & Tuleya 2004)

Usage:
    python create_future_mpi.py \
        --nex-gddp-baseline baseline_tas.nc \
        --nex-gddp-future future_tas.nc \
        --scenario-name 2050_ssp245 \
        --output-dir rundata/

Required NEX-GDDP format:
    Dimensions: (time/month, lat, lon)
    Variable: tas (near-surface air temperature, K or °C)
    Coverage: Tropical/subtropical regions (40°S-40°N)
"""

import numpy as np
import xarray as xr
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def calculate_warming(baseline_tas, future_tas, ocean_fraction=0.8):
    """
    Calculate ocean warming from land temperature changes

    Parameters:
    -----------
    baseline_tas : xarray.DataArray
        Baseline near-surface air temperature (K or °C)
    future_tas : xarray.DataArray
        Future near-surface air temperature (K or °C)
    ocean_fraction : float
        Scaling factor (ocean warms slower than land, default 0.8)

    Returns:
    --------
    delta_sst : xarray.DataArray
        Estimated SST change (°C or K)
    """
    # Calculate temperature change
    delta_tas = future_tas - baseline_tas

    # Ocean warms ~80% as much as land in tropics
    delta_sst = delta_tas * ocean_fraction

    return delta_sst


def scale_mpi(mpi_baseline, delta_sst, scaling_factor=0.045):
    """
    Scale MPI based on SST change

    Based on Emanuel (1987) and meta-analysis:
    - ~4-5% increase in intensity per 1°C SST warming
    - Conservative estimate: 4.5%

    Parameters:
    -----------
    mpi_baseline : xarray.Dataset
        Baseline MPI file from IRIS
    delta_sst : xarray.DataArray
        SST change (°C or K)
    scaling_factor : float
        MPI change per degree warming (default 0.045 = 4.5%)

    Returns:
    --------
    mpi_future : xarray.Dataset
        Modified MPI for future scenario
    """
    # Calculate MPI scaling factor
    # MPI_future = MPI_baseline × (1 + scaling_factor × ΔT)
    scaling = 1 + (scaling_factor * delta_sst)

    # Apply scaling to MPI vmax
    mpi_future = mpi_baseline.copy(deep=True)

    # Need to interpolate delta_sst to MPI grid if needed
    # Check if already on same grid
    if hasattr(delta_sst, 'latitude') and hasattr(delta_sst, 'longitude'):
        # Already on MPI grid
        delta_sst_regrid = delta_sst
    elif hasattr(delta_sst, 'lat') and hasattr(delta_sst, 'lon'):
        # Rename and interpolate
        delta_sst_regrid = delta_sst.interp(
            lat=mpi_baseline.latitude,
            lon=mpi_baseline.longitude,
            method='linear'
        ).rename({'lat': 'latitude', 'lon': 'longitude'})
    else:
        # Simple DataArray without coords - already correct shape
        delta_sst_regrid = delta_sst

    # Broadcast to match MPI dimensions (month, lat, lon)
    # If delta_sst has month dimension, use it; otherwise broadcast
    if 'month' in delta_sst_regrid.dims:
        scaling_broadcast = 1 + (scaling_factor * delta_sst_regrid)
    else:
        # Single value per location - broadcast to all months
        scaling_broadcast = 1 + (scaling_factor * delta_sst_regrid)

    # Apply scaling
    mpi_future['vmax'] = mpi_baseline['vmax'] * scaling_broadcast

    # Ensure non-negative and reasonable values
    mpi_future['vmax'] = mpi_future['vmax'].clip(min=0, max=150)

    return mpi_future


def calculate_climatology(tas_data):
    """
    Calculate monthly climatology from NEX-GDDP data

    Parameters:
    -----------
    tas_data : xarray.Dataset or DataArray
        NEX-GDDP temperature data with time dimension

    Returns:
    --------
    tas_clim : xarray.DataArray
        Monthly climatology (12 months)
    """
    # Get tas variable
    if isinstance(tas_data, xr.Dataset):
        tas = tas_data['tas']
    else:
        tas = tas_data

    # Group by month and calculate mean
    if 'time' in tas.dims:
        tas_clim = tas.groupby('time.month').mean('time')
    elif 'month' in tas.dims:
        # Already climatology
        tas_clim = tas
    else:
        raise ValueError("Data must have 'time' or 'month' dimension")

    return tas_clim


def main():
    parser = argparse.ArgumentParser(
        description='Create future climate MPI files for IRIS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using NEX-GDDP data:
  python create_future_mpi.py \\
      --nex-gddp-baseline nex_tas_1980-2014.nc \\
      --nex-gddp-future nex_tas_2041-2060_ssp245.nc \\
      --scenario-name 2050_ssp245

  # Using pre-calculated warming:
  python create_future_mpi.py \\
      --warming 2.0 \\
      --scenario-name 2050_2degC
        """
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--nex-gddp-baseline', type=str,
                            help='NEX-GDDP baseline tas file (NetCDF)')
    input_group.add_argument('--warming', type=float,
                            help='Global mean warming (°C) - simple approach')

    parser.add_argument('--nex-gddp-future', type=str,
                       help='NEX-GDDP future tas file (NetCDF, required with --nex-gddp-baseline)')

    # Output options
    parser.add_argument('--scenario-name', type=str, required=True,
                       help='Scenario name (e.g., 2050_ssp245, 2070_ssp585)')
    parser.add_argument('--output-dir', type=str, default='rundata/',
                       help='Output directory (default: rundata/)')
    parser.add_argument('--iris-baseline-mpi', type=str,
                       default='rundata/mpi_vmax_mm_clim_halfdeg_2int.nc',
                       help='Baseline IRIS MPI file')

    # Advanced options
    parser.add_argument('--ocean-fraction', type=float, default=0.8,
                       help='Ocean/land warming ratio (default: 0.8)')
    parser.add_argument('--scaling-factor', type=float, default=0.045,
                       help='MPI change per °C (default: 0.045 = 4.5%%)')

    args = parser.parse_args()

    # Validate inputs
    if args.nex_gddp_baseline and not args.nex_gddp_future:
        parser.error("--nex-gddp-future is required when using --nex-gddp-baseline")

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("IRIS Future Climate MPI Generator")
    print("=" * 70)
    print(f"Scenario: {args.scenario_name}")
    print(f"Scaling: {args.scaling_factor*100:.1f}% MPI increase per 1°C SST warming")
    print(f"Ocean/land warming ratio: {args.ocean_fraction}")
    print()

    # Load baseline IRIS MPI
    print("Loading baseline IRIS MPI...")
    mpi_baseline = xr.open_dataset(args.iris_baseline_mpi)
    print(f"  Baseline MPI range: {float(mpi_baseline.vmax.min()):.1f} to "
          f"{float(mpi_baseline.vmax.max()):.1f} m/s")
    print()

    # Calculate warming
    if args.warming:
        # Simple uniform warming approach
        print(f"Using uniform warming: {args.warming}°C")

        # Create uniform warming field matching MPI grid
        delta_sst = xr.DataArray(
            np.ones_like(mpi_baseline.vmax[0]) * args.warming,
            coords={'latitude': mpi_baseline.latitude,
                   'longitude': mpi_baseline.longitude},
            dims=['latitude', 'longitude']
        )

    else:
        # Calculate from NEX-GDDP data
        print("Loading NEX-GDDP data...")
        print(f"  Baseline: {args.nex_gddp_baseline}")
        print(f"  Future:   {args.nex_gddp_future}")

        baseline_data = xr.open_dataset(args.nex_gddp_baseline)
        future_data = xr.open_dataset(args.nex_gddp_future)

        # Calculate climatologies
        print("Calculating climatologies...")
        baseline_clim = calculate_climatology(baseline_data)
        future_clim = calculate_climatology(future_data)

        # Convert to Celsius if in Kelvin
        if baseline_clim.max() > 200:  # Likely in Kelvin
            print("  Converting from Kelvin to Celsius")
            baseline_clim = baseline_clim - 273.15
            future_clim = future_clim - 273.15

        # Calculate warming
        print("Calculating ocean warming...")
        delta_sst = calculate_warming(baseline_clim, future_clim, args.ocean_fraction)

        # Report statistics
        print(f"  Mean land warming: {float(delta_sst.mean() / args.ocean_fraction):.2f}°C")
        print(f"  Mean ocean warming (×{args.ocean_fraction}): {float(delta_sst.mean()):.2f}°C")
        print(f"  Max warming: {float(delta_sst.max()):.2f}°C")
        print(f"  Min warming: {float(delta_sst.min()):.2f}°C")

    print()

    # Scale MPI
    print("Scaling MPI for future climate...")
    mpi_future = scale_mpi(mpi_baseline, delta_sst, args.scaling_factor)

    # Calculate changes
    mpi_change = mpi_future['vmax'] - mpi_baseline['vmax']
    mpi_change_pct = (mpi_change / mpi_baseline['vmax']) * 100

    print(f"  Future MPI range: {float(mpi_future.vmax.min()):.1f} to "
          f"{float(mpi_future.vmax.max()):.1f} m/s")
    print(f"  Mean MPI change: {float(mpi_change.mean()):.2f} m/s "
          f"({float(mpi_change_pct.mean()):.1f}%)")
    print(f"  Max MPI change: {float(mpi_change.max()):.2f} m/s "
          f"({float(mpi_change_pct.max()):.1f}%)")
    print()

    # Add metadata
    mpi_future.attrs['source'] = 'IRIS MPI scaled for future climate'
    mpi_future.attrs['baseline_file'] = args.iris_baseline_mpi
    mpi_future.attrs['scenario'] = args.scenario_name
    mpi_future.attrs['scaling_method'] = f'{args.scaling_factor*100}% per degree'
    mpi_future.attrs['ocean_fraction'] = args.ocean_fraction

    if args.warming:
        mpi_future.attrs['warming'] = f'{args.warming}°C uniform'
    else:
        mpi_future.attrs['nex_gddp_baseline'] = args.nex_gddp_baseline
        mpi_future.attrs['nex_gddp_future'] = args.nex_gddp_future
        mpi_future.attrs['mean_warming'] = f'{float(delta_sst.mean()):.2f}°C'

    # Save
    output_file = output_path / f'mpi_vmax_mm_clim_{args.scenario_name}.nc'
    print(f"Saving to: {output_file}")
    mpi_future.to_netcdf(output_file)

    print()
    print("✓ Complete!")
    print()
    print("Next steps:")
    print(f"1. Copy to IRIS rundata:")
    print(f"   cp {output_file} rundata/mpi_vmax_mm_clim_halfdeg_2int.nc")
    print()
    print(f"2. Or modify iris.py to load this file:")
    print(f"   da_mm_clim = xr.open_dataset(")
    print(f"       'rundata/mpi_vmax_mm_clim_{args.scenario_name}.nc').vmax")
    print()
    print(f"3. Run IRIS to generate {args.scenario_name} synthetic tracks")
    print()
    print(f"4. Process with hazard mapping tools:")
    print(f"   python iris_hazard_mapping.py \\")
    print(f"       --input-dir out_txt/{args.scenario_name}/ \\")
    print(f"       --scenario-name {args.scenario_name}")
    print("=" * 70)


if __name__ == '__main__':
    main()
