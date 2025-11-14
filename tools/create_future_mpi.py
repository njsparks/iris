#!/usr/bin/env python3
"""
IRIS Future Climate MPI Generator
Creates modified MPI files for future climate scenarios

Methodology:
- MPI increases ~4.5% per 1°C SST warming (Emanuel 1987, Knutson & Tuleya 2004)

Two input modes:
1. CMIP6 SST: Direct ocean temperature from climate models (RECOMMENDED)
2. Uniform warming: Simple global mean warming value for sensitivity testing

Usage:
    # CMIP6 SST (recommended):
    python create_future_mpi.py \
        --cmip6-baseline tos_ensemble-mean_historical_1980-2014.nc \
        --cmip6-future tos_ensemble-mean_ssp245_2041-2060.nc \
        --scenario-name 2050_ssp245

    # Simple uniform warming:
    python create_future_mpi.py \
        --warming 2.0 \
        --scenario-name 2050_2degC

Required CMIP6 format:
    Variable: 'tos' (sea surface temperature, K or °C)
    Dimensions: (time/month, lat/lon or latitude/longitude)
    Coverage: Tropical/subtropical regions (40°S-40°N)
"""

import numpy as np
import xarray as xr
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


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
    # Apply scaling to MPI vmax
    mpi_future = mpi_baseline.copy(deep=True)

    # Regrid delta_sst to MPI grid if needed
    if 'latitude' in delta_sst.dims and 'longitude' in delta_sst.dims:
        # Already on MPI grid
        delta_sst_regrid = delta_sst
    elif 'lat' in delta_sst.dims and 'lon' in delta_sst.dims:
        # Regular grid with lat/lon - interpolate and rename
        print("  Regridding from lat/lon to MPI grid...")
        delta_sst_interp = delta_sst.interp(
            lat=mpi_baseline.latitude.values,
            lon=mpi_baseline.longitude.values,
            method='linear'
        )
        delta_sst_regrid = delta_sst_interp.rename({'lat': 'latitude', 'lon': 'longitude'})
    elif 'latitude' in delta_sst.coords and 'longitude' in delta_sst.coords:
        # Curvilinear grid (CMIP6 native) - regrid using scipy
        print("  Regridding from curvilinear to regular lat/lon...")
        from scipy.interpolate import griddata

        # Create regular grid matching MPI
        lat_regular = mpi_baseline.latitude.values
        lon_regular = mpi_baseline.longitude.values

        # Extract curvilinear coordinates and values
        lat_curv = delta_sst.coords['latitude'].values
        lon_curv = delta_sst.coords['longitude'].values

        # Average over month dimension if present
        if 'month' in delta_sst.dims:
            values_to_grid = delta_sst.mean('month').values
        else:
            values_to_grid = delta_sst.values

        # Flatten and remove NaN
        lat_flat = lat_curv.flatten()
        lon_flat = lon_curv.flatten()
        val_flat = values_to_grid.flatten()
        valid = ~np.isnan(val_flat)
        lat_flat = lat_flat[valid]
        lon_flat = lon_flat[valid]
        val_flat = val_flat[valid]

        # Interpolate to regular grid
        lon_grid, lat_grid = np.meshgrid(lon_regular, lat_regular)
        values_regular = griddata(
            (lon_flat, lat_flat), val_flat,
            (lon_grid, lat_grid),
            method='nearest'
        )

        # Create DataArray on regular grid
        delta_sst_regrid = xr.DataArray(
            values_regular,
            coords={'latitude': lat_regular, 'longitude': lon_regular},
            dims=['latitude', 'longitude']
        )
    else:
        # Assume already correct shape
        delta_sst_regrid = delta_sst

    # Calculate scaling: MPI_future = MPI_baseline × (1 + scaling_factor × ΔT)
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


def calculate_climatology(data):
    """
    Calculate monthly climatology from CMIP6 data

    Parameters:
    -----------
    data : xarray.Dataset or DataArray
        CMIP6 SST data with time dimension

    Returns:
    --------
    clim : xarray.DataArray
        Monthly climatology (12 months)
    """
    # Get tos variable
    if isinstance(data, xr.Dataset):
        if 'tos' in data.data_vars:
            temp = data['tos']
        else:
            raise ValueError(f"'tos' variable not found. Available: {list(data.data_vars)}")
    else:
        temp = data

    # Group by month and calculate mean
    if 'time' in temp.dims:
        clim = temp.groupby('time.month').mean('time')
    elif 'month' in temp.dims:
        # Already climatology
        clim = temp
    else:
        raise ValueError("Data must have 'time' or 'month' dimension")

    return clim


def main():
    parser = argparse.ArgumentParser(
        description='Create future climate MPI files for IRIS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using CMIP6 SST (recommended):
  python create_future_mpi.py \\
      --cmip6-baseline tos_ensemble-mean_historical_1980-2014.nc \\
      --cmip6-future tos_ensemble-mean_ssp245_2041-2060.nc \\
      --scenario-name 2050_ssp245

  # Using simple uniform warming:
  python create_future_mpi.py \\
      --warming 2.0 \\
      --scenario-name 2050_2degC
        """
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--cmip6-baseline', type=str,
                            help='CMIP6 baseline SST file (tos variable, NetCDF)')
    input_group.add_argument('--warming', type=float,
                            help='Global mean warming (°C) - uniform approach')

    parser.add_argument('--cmip6-future', type=str,
                       help='CMIP6 future SST file (NetCDF, required with --cmip6-baseline)')

    # Output options
    parser.add_argument('--scenario-name', type=str, required=True,
                       help='Scenario name (e.g., 2050_ssp245, 2070_ssp585)')
    parser.add_argument('--output-dir', type=str, default='rundata/',
                       help='Output directory (default: rundata/)')
    parser.add_argument('--iris-baseline-mpi', type=str,
                       default='rundata/mpi_vmax_mm_clim_halfdeg_2int.nc',
                       help='Baseline IRIS MPI file')

    # Advanced options
    parser.add_argument('--scaling-factor', type=float, default=0.045,
                       help='MPI change per °C (default: 0.045 = 4.5%%)')

    args = parser.parse_args()

    # Validate inputs
    if args.cmip6_baseline and not args.cmip6_future:
        parser.error("--cmip6-future is required when using --cmip6-baseline")

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("IRIS Future Climate MPI Generator")
    print("=" * 70)
    print(f"Scenario: {args.scenario_name}")
    print(f"Scaling: {args.scaling_factor*100:.1f}% MPI increase per 1°C SST warming")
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
        print()

        # Create uniform warming field matching MPI grid
        delta_sst = xr.DataArray(
            np.ones_like(mpi_baseline.vmax[0]) * args.warming,
            coords={'latitude': mpi_baseline.latitude,
                   'longitude': mpi_baseline.longitude},
            dims=['latitude', 'longitude']
        )

    else:
        # Calculate from CMIP6 SST data
        print("Using CMIP6 SST data")
        print(f"  Baseline: {args.cmip6_baseline}")
        print(f"  Future:   {args.cmip6_future}")
        print()

        baseline_data = xr.open_dataset(args.cmip6_baseline)
        future_data = xr.open_dataset(args.cmip6_future)

        # Calculate climatologies
        print("Calculating SST climatologies...")
        baseline_clim = calculate_climatology(baseline_data)
        future_clim = calculate_climatology(future_data)

        # Convert to Celsius if in Kelvin
        if baseline_clim.max() > 200:  # Likely in Kelvin
            print("  Converting from Kelvin to Celsius")
            baseline_clim = baseline_clim - 273.15
            future_clim = future_clim - 273.15

        # Calculate SST change
        print("Calculating SST warming...")
        delta_sst = future_clim - baseline_clim

        # Report statistics
        print(f"  Mean SST warming: {float(delta_sst.mean()):.2f}°C")
        print(f"  Max SST warming: {float(delta_sst.max()):.2f}°C")
        print(f"  Min SST warming: {float(delta_sst.min()):.2f}°C")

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

    if args.warming:
        mpi_future.attrs['input_type'] = 'uniform_warming'
        mpi_future.attrs['warming'] = f'{args.warming}°C uniform'
    else:
        mpi_future.attrs['input_type'] = 'cmip6_sst'
        mpi_future.attrs['cmip6_baseline'] = args.cmip6_baseline
        mpi_future.attrs['cmip6_future'] = args.cmip6_future
        mpi_future.attrs['mean_sst_warming'] = f'{float(delta_sst.mean()):.2f}°C'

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
    print(f"   python tools/iris_hazard_mapping.py \\")
    print(f"       --input-dir out_txt/{args.scenario_name}/ \\")
    print(f"       --scenario-name {args.scenario_name}")
    print("=" * 70)


if __name__ == '__main__':
    main()
