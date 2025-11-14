#!/usr/bin/env python3
"""
Download CMIP6 SST (tos) data from AWS S3 for IRIS climate scenarios

This script downloads sea surface temperature projections from CMIP6 models
stored on AWS S3 and prepares them for use with create_future_mpi.py

Usage:
    # List available models
    python download_cmip6_sst.py --list-models

    # Download single model
    python download_cmip6_sst.py \
        --model ACCESS-ESM1-5 \
        --scenario ssp245 \
        --output-dir cmip6_data/

    # Download multiple models for ensemble
    python download_cmip6_sst.py \
        --models ACCESS-ESM1-5 GFDL-ESM4 MRI-ESM2-0 CNRM-CM6-1 \
        --scenarios historical ssp245 ssp585 \
        --output-dir cmip6_data/
"""

import argparse
import pandas as pd
import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

try:
    import s3fs
    HAS_S3FS = True
except ImportError:
    HAS_S3FS = False
    print("Warning: s3fs not installed. Install with: pip install s3fs")


# Recommended models for tropical cyclone work
RECOMMENDED_MODELS = {
    'tier1_highres': [
        'CNRM-CM6-1-HR',   # High-res, good all-around
        'CMCC-CM2-HR4',    # High-res Italian model
        'HadGEM3-GC31-HM', # UK Met Office high-res
    ],
    'tier2_standard': [
        'ACCESS-ESM1-5',   # Australian, good for Southern Hemisphere
        'GFDL-ESM4',       # NOAA, good for Atlantic
        'MRI-ESM2-0',      # Japanese, good for Pacific
        'MIROC6',          # Japanese
        'CNRM-CM6-1',      # French, standard resolution
        'CanESM5',         # Canadian
    ],
    'recommended_ensemble': [
        'ACCESS-ESM1-5',   # Southern Hemisphere
        'GFDL-ESM4',       # Atlantic
        'MRI-ESM2-0',      # Pacific
        'CNRM-CM6-1',      # Global
    ]
}


def list_available_models(catalog_url='https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.csv'):
    """
    List all CMIP6 models with SST data on AWS S3

    Returns:
    --------
    models_df : pandas.DataFrame
        Available models with metadata
    """
    print("Loading CMIP6 catalog from AWS S3...")
    print(f"URL: {catalog_url}")

    # Download catalog
    df = pd.read_csv(catalog_url)

    # Filter for SST (tos) monthly ocean data
    sst_df = df[
        (df['variable_id'] == 'tos') &
        (df['table_id'] == 'Omon')
    ].copy()

    print(f"\nTotal CMIP6 entries: {len(df)}")
    print(f"SST (tos) entries: {len(sst_df)}")

    # Summarize by model and scenario
    summary = sst_df.groupby(['source_id', 'experiment_id']).size().reset_index()
    summary.columns = ['model', 'scenario', 'count']

    return sst_df, summary


def print_model_recommendations():
    """Print recommended models for tropical cyclone work"""
    print("\n" + "=" * 70)
    print("RECOMMENDED MODELS FOR TROPICAL CYCLONES")
    print("=" * 70)

    print("\nTier 1 - HighResMIP (25-50km resolution, best for TCs):")
    for model in RECOMMENDED_MODELS['tier1_highres']:
        print(f"  • {model}")

    print("\nTier 2 - Standard CMIP6 (100-250km resolution, good enough):")
    for model in RECOMMENDED_MODELS['tier2_standard']:
        print(f"  • {model}")

    print("\nRecommended 4-model ensemble:")
    for model in RECOMMENDED_MODELS['recommended_ensemble']:
        print(f"  • {model}")

    print("\n" + "=" * 70)


def download_model_sst(model, scenario, period, output_dir,
                       catalog_df, s3_client=None):
    """
    Download SST data for a specific model and scenario

    Parameters:
    -----------
    model : str
        CMIP6 model name (e.g., 'ACCESS-ESM1-5')
    scenario : str
        Experiment ID ('historical', 'ssp245', 'ssp585', etc.)
    period : tuple
        (start_year, end_year) e.g., (1980, 2014)
    output_dir : Path
        Output directory
    catalog_df : pandas.DataFrame
        CMIP6 catalog dataframe
    s3_client : s3fs.S3FileSystem
        S3 client (created if None)

    Returns:
    --------
    output_file : Path
        Path to downloaded/processed file
    """
    # Find zarr store in catalog
    model_data = catalog_df[
        (catalog_df['source_id'] == model) &
        (catalog_df['experiment_id'] == scenario) &
        (catalog_df['variable_id'] == 'tos') &
        (catalog_df['table_id'] == 'Omon')
    ]

    if len(model_data) == 0:
        print(f"  ⚠ No data found for {model} {scenario}")
        return None

    # Use first ensemble member if multiple available
    if len(model_data) > 1:
        print(f"  Multiple ensemble members found, using first: {model_data.iloc[0]['member_id']}")
        model_data = model_data.iloc[[0]]

    zarr_path = model_data.iloc[0]['zstore']

    print(f"  Downloading {model} {scenario}...")
    print(f"    Path: {zarr_path}")

    # Create S3 client if needed
    if s3_client is None:
        if not HAS_S3FS:
            raise ImportError("s3fs required. Install with: pip install s3fs")
        s3_client = s3fs.S3FileSystem(anon=True)

    try:
        # Open zarr dataset
        mapper = s3_client.get_mapper(zarr_path)
        ds = xr.open_zarr(mapper, consolidated=True)

        # Select time period
        start_year, end_year = period
        ds_period = ds.sel(time=slice(f'{start_year}', f'{end_year}'))

        # Calculate monthly climatology
        print(f"    Computing climatology for {start_year}-{end_year}...")
        tos_clim = ds_period['tos'].groupby('time.month').mean('time')

        # Subset to tropical/subtropical (40S-40N) to reduce size
        # Handle both regular and curvilinear grids
        if 'lat' in tos_clim.dims:
            # Regular grid - can use sel()
            tos_clim = tos_clim.sel(lat=slice(-40, 40))
        elif 'latitude' in tos_clim.dims:
            # Regular grid - can use sel()
            tos_clim = tos_clim.sel(latitude=slice(-40, 40))
        elif 'latitude' in tos_clim.coords:
            # Curvilinear grid - use where()
            print(f"    Subsetting to tropics (40S-40N) using curvilinear coordinates...")
            lat_vals = tos_clim.coords['latitude']
            mask = (lat_vals >= -40) & (lat_vals <= 40)
            tos_clim = tos_clim.where(mask, drop=True)

        # Convert to Celsius if in Kelvin
        if tos_clim.max() > 200:
            print(f"    Converting from Kelvin to Celsius")
            tos_clim = tos_clim - 273.15

        # Save to NetCDF
        scenario_str = scenario.replace('ssp', 'ssp')
        period_str = f"{start_year}-{end_year}"
        output_file = output_dir / f'tos_{model}_{scenario_str}_{period_str}.nc'

        print(f"    Saving to {output_file}...")
        tos_clim.to_netcdf(output_file)

        print(f"  ✓ {model} {scenario} complete")
        print(f"    Shape: {tos_clim.shape}")
        print(f"    Mean SST: {float(tos_clim.mean()):.2f}°C")

        return output_file

    except Exception as e:
        print(f"  ✗ Error downloading {model} {scenario}: {e}")
        return None


def create_ensemble_mean(model_files, output_file):
    """
    Create multi-model ensemble mean

    Parameters:
    -----------
    model_files : list
        List of NetCDF file paths from different models
    output_file : Path
        Output file path for ensemble mean

    Returns:
    --------
    ensemble_mean : xarray.DataArray
        Ensemble mean SST
    """
    print("\nCreating multi-model ensemble mean...")
    print(f"  Models: {len(model_files)}")

    datasets = []
    valid_models = []

    for f in model_files:
        if f is not None and f.exists():
            ds = xr.open_dataset(f)
            datasets.append(ds['tos'])
            valid_models.append(f.stem)
        else:
            print(f"  Skipping missing file: {f}")

    if len(datasets) == 0:
        print("  ✗ No valid datasets for ensemble")
        return None

    print(f"  Valid models: {len(datasets)}/{len(model_files)}")

    # Concatenate along new 'model' dimension
    ensemble = xr.concat(datasets, dim='model')

    # Calculate mean across models
    ensemble_mean = ensemble.mean(dim='model')

    # Save
    print(f"  Saving ensemble mean to {output_file}...")
    ensemble_mean.to_netcdf(output_file)

    print(f"  ✓ Ensemble mean created")
    print(f"    Mean SST: {float(ensemble_mean.mean()):.2f}°C")
    print(f"    Models used: {', '.join([m.split('_')[1] for m in valid_models])}")

    return ensemble_mean


def main():
    parser = argparse.ArgumentParser(
        description='Download CMIP6 SST data for IRIS climate scenarios',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List available models
  python download_cmip6_sst.py --list-models

  # Download recommended 4-model ensemble
  python download_cmip6_sst.py --recommended-ensemble

  # Download specific model
  python download_cmip6_sst.py \\
      --model ACCESS-ESM1-5 \\
      --scenarios historical ssp245 ssp585

  # Custom ensemble
  python download_cmip6_sst.py \\
      --models ACCESS-ESM1-5 GFDL-ESM4 MRI-ESM2-0 CNRM-CM6-1 \\
      --scenarios historical ssp245 ssp585 \\
      --create-ensemble
        """
    )

    # Action options
    parser.add_argument('--list-models', action='store_true',
                       help='List all available models and exit')
    parser.add_argument('--show-recommendations', action='store_true',
                       help='Show recommended models and exit')

    # Download options
    parser.add_argument('--model', type=str,
                       help='Single model to download')
    parser.add_argument('--models', type=str, nargs='+',
                       help='Multiple models to download')
    parser.add_argument('--recommended-ensemble', action='store_true',
                       help='Download recommended 4-model ensemble')

    # Scenario options
    parser.add_argument('--scenarios', type=str, nargs='+',
                       default=['historical', 'ssp245', 'ssp585'],
                       help='Scenarios to download (default: historical ssp245 ssp585)')

    # Time periods
    parser.add_argument('--historical-period', type=int, nargs=2,
                       default=[1980, 2014],
                       help='Historical period (default: 1980 2014)')
    parser.add_argument('--future-periods', type=str, nargs='+',
                       default=['2021-2040', '2041-2060', '2061-2080'],
                       help='Future periods (default: 2021-2040 2041-2060 2061-2080)')

    # Output options
    parser.add_argument('--output-dir', type=str, default='cmip6_sst_data/',
                       help='Output directory (default: cmip6_sst_data/)')
    parser.add_argument('--create-ensemble', action='store_true',
                       help='Create multi-model ensemble mean')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CMIP6 SST Downloader for IRIS")
    print("=" * 70)

    # Load catalog
    catalog_df, summary = list_available_models()

    # List models and exit
    if args.list_models:
        print("\nAvailable models with SST data:")
        models = sorted(summary['model'].unique())
        for model in models:
            scenarios = summary[summary['model'] == model]['scenario'].values
            print(f"  {model}: {', '.join(scenarios)}")
        print(f"\nTotal models: {len(models)}")
        return

    # Show recommendations and exit
    if args.show_recommendations:
        print_model_recommendations()
        return

    # Determine which models to download
    if args.recommended_ensemble:
        models = RECOMMENDED_MODELS['recommended_ensemble']
        print("\nDownloading recommended 4-model ensemble:")
        for m in models:
            print(f"  • {m}")
    elif args.models:
        models = args.models
    elif args.model:
        models = [args.model]
    else:
        parser.error("Specify --model, --models, or --recommended-ensemble")

    # Parse time periods
    hist_start, hist_end = args.historical_period
    future_periods_parsed = []
    for period_str in args.future_periods:
        start, end = period_str.split('-')
        future_periods_parsed.append((int(start), int(end)))

    # Create S3 client
    if HAS_S3FS:
        s3 = s3fs.S3FileSystem(anon=True)
    else:
        print("\nERROR: s3fs not installed")
        print("Install with: pip install s3fs")
        return

    # Download data
    downloaded_files = {scenario: [] for scenario in args.scenarios}

    for model in models:
        print(f"\n{'='*70}")
        print(f"Model: {model}")
        print(f"{'='*70}")

        for scenario in args.scenarios:
            if scenario == 'historical':
                period = (hist_start, hist_end)
            else:
                # Use first future period for scenarios
                period = future_periods_parsed[0]
                # Adjust for specific time slices
                if '2050' in str(period) or 'mid-century' in str(period):
                    period = future_periods_parsed[1] if len(future_periods_parsed) > 1 else period
                elif '2070' in str(period) or 'late-century' in str(period):
                    period = future_periods_parsed[2] if len(future_periods_parsed) > 2 else period

            output_file = download_model_sst(
                model, scenario, period, output_dir,
                catalog_df, s3
            )

            if output_file:
                downloaded_files[scenario].append(output_file)

    # Create ensemble means
    if args.create_ensemble and len(models) > 1:
        print("\n" + "=" * 70)
        print("Creating Ensemble Means")
        print("=" * 70)

        for scenario in args.scenarios:
            if len(downloaded_files[scenario]) > 1:
                if scenario == 'historical':
                    period_str = f"{hist_start}-{hist_end}"
                else:
                    period_str = future_periods_parsed[0]
                    period_str = f"{period_str[0]}-{period_str[1]}"

                ensemble_file = output_dir / f'tos_ensemble-mean_{scenario}_{period_str}.nc'

                create_ensemble_mean(
                    downloaded_files[scenario],
                    ensemble_file
                )

    # Summary
    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)
    print(f"\nFiles saved to: {output_dir}")
    print(f"Total files: {sum(len(files) for files in downloaded_files.values())}")

    print("\nNext steps:")
    print("\n1. Use with create_future_mpi.py:")
    print("   # Single model:")
    print(f"   python create_future_mpi.py \\")
    print(f"       --cmip6-baseline {output_dir}/tos_<model>_historical_*.nc \\")
    print(f"       --cmip6-future {output_dir}/tos_<model>_ssp245_*.nc \\")
    print(f"       --scenario-name 2050_ssp245")
    print("\n   # Ensemble mean:")
    print(f"   python create_future_mpi.py \\")
    print(f"       --cmip6-baseline {output_dir}/tos_ensemble-mean_historical_*.nc \\")
    print(f"       --cmip6-future {output_dir}/tos_ensemble-mean_ssp245_*.nc \\")
    print(f"       --scenario-name 2050_ssp245_ensemble")

    print("\n2. Or use ensemble generation script (coming next)")
    print("=" * 70)


if __name__ == '__main__':
    main()
