#!/usr/bin/env python3
"""
IRIS Track Visualization Tool
Creates maps showing tropical cyclone tracks and statistics

Usage:
    python iris_track_visualization.py --input-dir out_txt/r01-10e-10y/ \
                                        --output-dir visualizations/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from pathlib import Path
import argparse
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Try cartopy for better maps, fallback to basic matplotlib
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("Warning: cartopy not available, using basic matplotlib")


def load_iris_tracks(input_dir, basins=None):
    """Load IRIS track data from text files"""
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

    return tracks_df


def plot_track_density(tracks_df, output_path, resolution=2.0):
    """
    Plot track density map (kernel density estimate of track points)
    """
    print("\nCreating track density map...")

    if HAS_CARTOPY:
        fig = plt.figure(figsize=(16, 10))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_global()
        ax.coastlines()
        ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none')
        ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    else:
        fig, ax = plt.subplots(figsize=(16, 10))

    # Create 2D histogram of track points
    lon_bins = np.arange(-180, 181, resolution)
    lat_bins = np.arange(-60, 61, resolution)

    H, xedges, yedges = np.histogram2d(
        tracks_df['lon'], tracks_df['lat'],
        bins=[lon_bins, lat_bins]
    )

    # Normalize by total storms
    H = H / tracks_df['tcid'].nunique() * 1000  # storms per 1000 synthetic years

    # Plot
    X, Y = np.meshgrid(lon_bins[:-1], lat_bins[:-1])
    levels = np.logspace(-1, 2, 20)  # Log scale for better visualization

    if HAS_CARTOPY:
        cf = ax.contourf(X, Y, H.T, levels=levels, cmap='YlOrRd',
                        transform=ccrs.PlateCarree(), extend='max')
    else:
        cf = ax.contourf(X, Y, H.T, levels=levels, cmap='YlOrRd', extend='max')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

    cbar = plt.colorbar(cf, ax=ax, label='Track density (storms per 1000 years)')
    ax.set_title('Tropical Cyclone Track Density', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_all_tracks_by_intensity(tracks_df, output_path, max_tracks=None):
    """
    Plot all tracks colored by intensity
    """
    print("\nCreating track map colored by intensity...")

    if HAS_CARTOPY:
        fig = plt.figure(figsize=(16, 10))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_global()
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none')
        ax.add_feature(cfeature.OCEAN, facecolor='white')
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, linewidth=0.5, alpha=0.5)
    else:
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

    # Saffir-Simpson scale colors
    # vmax in m/s: Cat1=33, Cat2=43, Cat3=50, Cat4=58, Cat5=70+
    vmax_levels = [0, 17.5, 33, 43, 50, 58, 200]
    colors = ['lightblue', 'yellow', 'orange', 'red', 'darkred', 'purple']
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(vmax_levels, cmap.N)

    # Group by storm
    grouped = tracks_df.groupby('tcid')

    # Limit number of tracks if specified
    if max_tracks is not None:
        storm_ids = np.random.choice(list(grouped.groups.keys()),
                                    size=min(max_tracks, len(grouped)),
                                    replace=False)
        grouped = {k: grouped.get_group(k) for k in storm_ids}
    else:
        grouped = dict(list(grouped))

    print(f"Plotting {len(grouped)} tracks...")

    for tcid, track in tqdm(grouped.items()):
        track = track.sort_values('timestep')

        # Create line segments colored by vmax
        points = np.array([track['lon'].values, track['lat'].values]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # Color by max wind speed
        vmax_values = track['vmax'].values[:-1]

        lc = LineCollection(segments, cmap=cmap, norm=norm,
                           linewidth=0.5, alpha=0.3, zorder=1)
        lc.set_array(vmax_values)

        if HAS_CARTOPY:
            ax.add_collection(lc)
        else:
            ax.add_collection(lc)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Maximum wind speed (m/s)', ticks=vmax_levels)
    cbar.ax.set_yticklabels(['TD', 'TS', 'Cat1', 'Cat2', 'Cat3', 'Cat4', 'Cat5'])

    ax.set_title(f'Tropical Cyclone Tracks Colored by Intensity ({len(grouped)} storms)',
                fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_intensity_histogram(tracks_df, output_path):
    """
    Plot histogram of maximum intensities
    """
    print("\nCreating intensity histogram...")

    # Get lifetime maximum intensity for each storm
    max_intensity = tracks_df.groupby('tcid')['vmax'].max()

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create histogram
    bins = np.arange(15, 85, 2.5)
    ax.hist(max_intensity, bins=bins, edgecolor='black', alpha=0.7)

    # Add Saffir-Simpson category lines
    cat_boundaries = [33, 43, 50, 58, 70]
    cat_labels = ['Cat 1', 'Cat 2', 'Cat 3', 'Cat 4', 'Cat 5']

    for i, (bound, label) in enumerate(zip(cat_boundaries, cat_labels)):
        ax.axvline(bound, color='red', linestyle='--', linewidth=1, alpha=0.7)
        ax.text(bound + 1, ax.get_ylim()[1] * 0.9, label,
               rotation=0, fontsize=9, color='red')

    ax.set_xlabel('Lifetime Maximum Wind Speed (m/s)', fontsize=12)
    ax.set_ylabel('Number of Storms', fontsize=12)
    ax.set_title('Distribution of Storm Intensities', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_basin_statistics(tracks_df, output_path):
    """
    Plot statistics by basin
    """
    print("\nCreating basin statistics...")

    # Count storms by basin
    basin_counts = tracks_df.groupby('basin')['tcid'].nunique()

    # Average intensity by basin
    basin_intensity = tracks_df.groupby(['basin', 'tcid'])['vmax'].max().groupby('basin').mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Storm counts
    basin_counts.plot(kind='bar', ax=ax1, color='steelblue', edgecolor='black')
    ax1.set_xlabel('Basin', fontsize=12)
    ax1.set_ylabel('Number of Storms', fontsize=12)
    ax1.set_title('Storm Count by Basin', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')

    # Plot 2: Average intensity
    basin_intensity.plot(kind='bar', ax=ax2, color='coral', edgecolor='black')
    ax2.set_xlabel('Basin', fontsize=12)
    ax2.set_ylabel('Average Maximum Wind Speed (m/s)', fontsize=12)
    ax2.set_title('Average Storm Intensity by Basin', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='IRIS Track Visualization Tool')
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Input directory with IRIS text files')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for visualizations')
    parser.add_argument('--basins', type=str, nargs='+', default=None,
                       help='Basin codes to process (default: all)')
    parser.add_argument('--max-tracks', type=int, default=None,
                       help='Maximum number of tracks to plot (for performance)')
    parser.add_argument('--scenario-name', type=str, default='baseline',
                       help='Scenario name for output files')

    args = parser.parse_args()

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load tracks
    tracks_df = load_iris_tracks(args.input_dir, args.basins)

    # Create visualizations
    plot_track_density(
        tracks_df,
        output_path / f'track_density_{args.scenario_name}.png'
    )

    plot_all_tracks_by_intensity(
        tracks_df,
        output_path / f'tracks_by_intensity_{args.scenario_name}.png',
        max_tracks=args.max_tracks
    )

    plot_intensity_histogram(
        tracks_df,
        output_path / f'intensity_histogram_{args.scenario_name}.png'
    )

    plot_basin_statistics(
        tracks_df,
        output_path / f'basin_statistics_{args.scenario_name}.png'
    )

    print(f"\n✓ Complete! Visualizations saved to {args.output_dir}")


if __name__ == '__main__':
    main()
