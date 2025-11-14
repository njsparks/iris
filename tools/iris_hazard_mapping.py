#!/usr/bin/env python3
"""
IRIS Hazard Mapping Tool
Converts IRIS tropical cyclone tracks to probabilistic wind hazard maps

Based on TCRM (Tropical Cyclone Risk Model) methodology:
- Rankine vortex wind field generation
- GEV extreme value statistics for return periods
- Exports to GeoTIFF and NetCDF formats

Usage:
    python iris_hazard_mapping.py --input-dir out_txt/r01-10e-10y/ \
                                   --output-dir hazard_maps/ \
                                   --resolution 0.05 \
                                   --return-periods 10 100 500
"""

import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from rasterio.transform import from_bounds
from pathlib import Path
import argparse
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Try to import scipy.stats for GEV, fallback available
try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not available, will use numpy percentiles instead of GEV")


class RankineWindField:
    """
    Rankine vortex wind field model
    Based on TCRM implementation
    """

    def __init__(self, vmax, rmw, r18=None):
        """
        Parameters:
        -----------
        vmax : float
            Maximum wind speed (m/s)
        rmw : float
            Radius of maximum winds (km)
        r18 : float, optional
            Radius to 18 m/s winds (km). Used to calculate shape parameter
        """
        self.vmax = vmax
        self.rmw = rmw

        # Calculate shape parameter from r18 if available (IRIS-specific)
        # This is better than TCRM's fixed alpha=0.5
        if r18 is not None and r18 > rmw:
            self.alpha = np.log(vmax / 17.5) / np.log(r18 / rmw)
            # Constrain to reasonable values
            self.alpha = np.clip(self.alpha, 0.3, 0.8)
        else:
            self.alpha = 0.5  # Default from TCRM

    def velocity(self, R):
        """
        Calculate wind speed at radius R from storm center

        Parameters:
        -----------
        R : array-like
            Distance from storm center (km)

        Returns:
        --------
        V : array-like
            Wind speed (m/s)
        """
        R = np.asarray(R)

        # Outside RMW: power law decay
        V = self.vmax * (self.rmw / R) ** self.alpha

        # Inside RMW: linear increase (solid body rotation)
        inside = R <= self.rmw
        V[inside] = self.vmax * (R[inside] / self.rmw)

        # Zero at center to avoid singularity
        V[R == 0] = 0

        return V


def great_circle_distance(lon1, lat1, lon2, lat2):
    """
    Calculate great circle distance using haversine formula

    Parameters:
    -----------
    lon1, lat1 : float or array
        Center point coordinates (degrees)
    lon2, lat2 : float or array
        Grid point coordinates (degrees)

    Returns:
    --------
    distance : array
        Distance in kilometers
    """
    R_earth = 6367.0  # Earth radius in km

    # Convert to radians
    lon1_rad = np.radians(lon1)
    lat1_rad = np.radians(lat1)
    lon2_rad = np.radians(lon2)
    lat2_rad = np.radians(lat2)

    # Haversine formula
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad

    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(np.abs(a)), np.sqrt(1 - np.abs(a)))

    distance = R_earth * c

    return distance


def load_iris_tracks(input_dir, basins=None):
    """
    Load IRIS track data from text files

    Parameters:
    -----------
    input_dir : str or Path
        Directory containing IRIS output text files
    basins : list, optional
        List of basin codes to load (e.g., ['NA', 'WP']).
        If None, loads all basins.

    Returns:
    --------
    tracks_df : pandas.DataFrame
        Combined track data
    """
    input_path = Path(input_dir)

    # Find all IRIS text files
    if basins is None:
        txt_files = sorted(input_path.glob('IRIS_*.txt'))
    else:
        txt_files = []
        for basin in basins:
            txt_files.extend(sorted(input_path.glob(f'IRIS_{basin}_*.txt')))

    if not txt_files:
        raise ValueError(f"No IRIS text files found in {input_dir}")

    print(f"Loading {len(txt_files)} track files...")

    # Load and combine all files
    dfs = []
    for f in txt_files:
        df = pd.read_csv(f, sep=' ', comment='#',
                        names=['tcid', 'basin', 'year', 'tc', 'month',
                               'timestep', 'lon', 'lat', 'vmax', 'pmin', 'rmw', 'r18'])
        dfs.append(df)

    tracks_df = pd.concat(dfs, ignore_index=True)

    print(f"Loaded {len(tracks_df)} track points from {tracks_df['tcid'].nunique()} storms")
    print(f"Basins: {sorted(tracks_df['basin'].unique())}")
    print(f"Years: {tracks_df['year'].min()} to {tracks_df['year'].max()}")

    return tracks_df


def create_wind_field_grid(tracks_df, lon_min, lon_max, lat_min, lat_max,
                           resolution=0.05, gust_factor=1.0):
    """
    Generate gridded wind fields from all tracks

    Parameters:
    -----------
    tracks_df : pandas.DataFrame
        IRIS track data
    lon_min, lon_max, lat_min, lat_max : float
        Grid boundaries (degrees)
    resolution : float
        Grid resolution (degrees)
    gust_factor : float
        Multiplier for gust winds (default 1.0 = sustained, 1.35 = 0.2s gust)

    Returns:
    --------
    max_wind_grid : numpy.array
        Maximum wind speed at each grid point (m/s)
    lon_grid, lat_grid : numpy.array
        Grid coordinate arrays
    """
    # Create grid
    lon_grid = np.arange(lon_min, lon_max + resolution, resolution)
    lat_grid = np.arange(lat_min, lat_max + resolution, resolution)

    LON, LAT = np.meshgrid(lon_grid, lat_grid)

    # Initialize maximum wind grid
    max_wind_grid = np.zeros_like(LON)

    # Group by storm ID
    grouped = tracks_df.groupby('tcid')

    print(f"\nGenerating wind fields on {LON.shape[0]}x{LON.shape[1]} grid...")
    print(f"Processing {len(grouped)} storms...")

    # Process each storm
    for tcid, track in tqdm(grouped, desc="Storms"):
        # Process each timestep along track
        for idx, point in track.iterrows():
            lon_c = point['lon']
            lat_c = point['lat']
            vmax = point['vmax']
            rmw = point['rmw']
            r18 = point['r18']

            # Skip if vmax is too low (< tropical storm threshold)
            if vmax < 17.5:
                continue

            # Calculate distance from this point to all grid cells
            R = great_circle_distance(lon_c, lat_c, LON, LAT)

            # Create wind field using Rankine vortex
            wind_model = RankineWindField(vmax, rmw, r18)
            V = wind_model.velocity(R)

            # Apply gust factor if requested
            V *= gust_factor

            # Retain maximum wind at each grid point
            max_wind_grid = np.maximum(max_wind_grid, V)

    return max_wind_grid, lon_grid, lat_grid


def aggregate_annual_maxima(tracks_df, lon_min, lon_max, lat_min, lat_max,
                            resolution=0.05, gust_factor=1.0):
    """
    Aggregate wind fields to annual maxima for each year

    Returns:
    --------
    annual_max : numpy.array
        Shape: (n_years, n_lat, n_lon)
    lon_grid, lat_grid : numpy.array
        Grid coordinates
    """
    years = sorted(tracks_df['year'].unique())
    n_years = len(years)

    print(f"\nAggregating to annual maxima for {n_years} years...")

    # Create grid
    lon_grid = np.arange(lon_min, lon_max + resolution, resolution)
    lat_grid = np.arange(lat_min, lat_max + resolution, resolution)
    n_lat, n_lon = len(lat_grid), len(lon_grid)

    # Initialize annual maxima array
    annual_max = np.zeros((n_years, n_lat, n_lon))

    # Process each year
    for year_idx, year in enumerate(tqdm(years, desc="Years")):
        year_tracks = tracks_df[tracks_df['year'] == year]

        if len(year_tracks) > 0:
            max_wind, _, _ = create_wind_field_grid(
                year_tracks, lon_min, lon_max, lat_min, lat_max,
                resolution, gust_factor
            )
            annual_max[year_idx] = max_wind

    return annual_max, lon_grid, lat_grid


def fit_gev_return_periods(annual_max, return_periods, use_gev=True):
    """
    Fit GEV distribution and calculate return period wind speeds

    Parameters:
    -----------
    annual_max : numpy.array
        Annual maximum wind speeds, shape (n_years, n_lat, n_lon)
    return_periods : list
        Return periods to calculate (years), e.g., [10, 100, 500]
    use_gev : bool
        If True, use GEV distribution. If False, use empirical percentiles.

    Returns:
    --------
    rp_maps : dict
        Dictionary with return period as key and wind speed map as value
    """
    n_years, n_lat, n_lon = annual_max.shape
    rp_maps = {}

    print(f"\nCalculating return period maps...")

    for rp in return_periods:
        rp_maps[rp] = np.zeros((n_lat, n_lon))

    # Fit GEV at each grid point
    for i in tqdm(range(n_lat), desc="Latitude"):
        for j in range(n_lon):
            data = annual_max[:, i, j]

            # Skip if no wind at this location
            if data.max() <= 0:
                continue

            # Filter zeros for fitting
            data_nonzero = data[data > 0]

            if len(data_nonzero) < 10:  # Need enough data
                continue

            if use_gev and HAS_SCIPY:
                try:
                    # Fit GEV using scipy
                    # GEV type I (Gumbel) is often appropriate for wind
                    shape, loc, scale = stats.genextreme.fit(data)

                    # Calculate return period values
                    for rp in return_periods:
                        # Exceedance probability
                        prob = 1 - 1/rp
                        # GEV inverse CDF
                        v_rp = stats.genextreme.ppf(prob, shape, loc, scale)
                        rp_maps[rp][i, j] = max(0, v_rp)

                except:
                    # Fallback to empirical if fitting fails
                    for rp in return_periods:
                        percentile = (1 - 1/rp) * 100
                        rp_maps[rp][i, j] = np.percentile(data, percentile)
            else:
                # Use empirical percentiles
                for rp in return_periods:
                    percentile = (1 - 1/rp) * 100
                    rp_maps[rp][i, j] = np.percentile(data, percentile)

    return rp_maps


def export_to_geotiff(wind_map, lon_grid, lat_grid, output_path,
                     description="Wind speed", units="m/s"):
    """
    Export wind map to GeoTIFF format
    """
    # Create transform
    transform = from_bounds(
        lon_grid.min(), lat_grid.min(),
        lon_grid.max(), lat_grid.max(),
        width=len(lon_grid), height=len(lat_grid)
    )

    # Write GeoTIFF
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=wind_map.shape[0],
        width=wind_map.shape[1],
        count=1,
        dtype=wind_map.dtype,
        crs='EPSG:4326',
        transform=transform,
        compress='lzw'
    ) as dst:
        dst.write(wind_map, 1)
        dst.set_band_description(1, f"{description} ({units})")

    print(f"Exported GeoTIFF: {output_path}")


def export_to_netcdf(rp_maps, lon_grid, lat_grid, output_path,
                    metadata=None):
    """
    Export return period maps to NetCDF format
    """
    # Create xarray Dataset
    data_vars = {}
    for rp, wind_map in rp_maps.items():
        data_vars[f'wind_{rp}yr'] = (['lat', 'lon'], wind_map)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            'lon': lon_grid,
            'lat': lat_grid
        }
    )

    # Add attributes
    ds.attrs['title'] = 'IRIS Tropical Cyclone Wind Hazard Maps'
    ds.attrs['source'] = 'IRIS v0.1 - Imperial College Storm Model'
    ds.attrs['method'] = 'Rankine vortex + GEV statistics'

    if metadata:
        ds.attrs.update(metadata)

    for rp in rp_maps.keys():
        ds[f'wind_{rp}yr'].attrs['long_name'] = f'{rp}-year return period wind speed'
        ds[f'wind_{rp}yr'].attrs['units'] = 'm/s'
        ds[f'wind_{rp}yr'].attrs['return_period'] = rp

    # Save to NetCDF
    ds.to_netcdf(output_path)
    print(f"Exported NetCDF: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='IRIS Hazard Mapping Tool')
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Input directory with IRIS text files')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for hazard maps')
    parser.add_argument('--basins', type=str, nargs='+', default=None,
                       help='Basin codes to process (default: all)')
    parser.add_argument('--resolution', type=float, default=0.05,
                       help='Grid resolution in degrees (default: 0.05)')
    parser.add_argument('--return-periods', type=int, nargs='+',
                       default=[10, 100, 500],
                       help='Return periods in years (default: 10 100 500)')
    parser.add_argument('--gust-factor', type=float, default=1.0,
                       help='Gust factor (1.0=sustained, 1.35=0.2s gust)')
    parser.add_argument('--lon-min', type=float, default=None)
    parser.add_argument('--lon-max', type=float, default=None)
    parser.add_argument('--lat-min', type=float, default=None)
    parser.add_argument('--lat-max', type=float, default=None)
    parser.add_argument('--scenario-name', type=str, default='baseline',
                       help='Scenario name (e.g., baseline, 2030, 2050, 2070)')

    args = parser.parse_args()

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load tracks
    tracks_df = load_iris_tracks(args.input_dir, args.basins)

    # Determine grid bounds if not specified
    if args.lon_min is None:
        args.lon_min = tracks_df['lon'].min() - 5
    if args.lon_max is None:
        args.lon_max = tracks_df['lon'].max() + 5
    if args.lat_min is None:
        args.lat_min = max(tracks_df['lat'].min() - 5, -60)
    if args.lat_max is None:
        args.lat_max = min(tracks_df['lat'].max() + 5, 60)

    print(f"\nGrid bounds: lon [{args.lon_min}, {args.lon_max}], "
          f"lat [{args.lat_min}, {args.lat_max}]")
    print(f"Resolution: {args.resolution}°")
    print(f"Return periods: {args.return_periods}")

    # Aggregate to annual maxima
    annual_max, lon_grid, lat_grid = aggregate_annual_maxima(
        tracks_df, args.lon_min, args.lon_max, args.lat_min, args.lat_max,
        args.resolution, args.gust_factor
    )

    # Calculate return period maps
    rp_maps = fit_gev_return_periods(annual_max, args.return_periods)

    # Export to GeoTIFF (individual files)
    for rp, wind_map in rp_maps.items():
        geotiff_path = output_path / f'wind_hazard_{args.scenario_name}_{rp}yr.tif'
        export_to_geotiff(wind_map, lon_grid, lat_grid, geotiff_path,
                         description=f'{rp}-year return period wind speed')

    # Export to NetCDF (combined file)
    netcdf_path = output_path / f'wind_hazard_{args.scenario_name}.nc'
    metadata = {
        'scenario': args.scenario_name,
        'resolution_deg': args.resolution,
        'gust_factor': args.gust_factor,
        'n_years': len(annual_max)
    }
    export_to_netcdf(rp_maps, lon_grid, lat_grid, netcdf_path, metadata)

    print(f"\n✓ Complete! Hazard maps saved to {args.output_dir}")


if __name__ == '__main__':
    main()
