#!/usr/bin/env python3
"""
Quick visualization of Brisbane wind hazard map
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Load the NetCDF file
ds = xr.open_dataset('hazard_maps_brisbane/wind_hazard_brisbane_test.nc')

print("Brisbane 100-year Wind Hazard Map")
print("=" * 50)
print(f"\nDataset info:")
print(ds)

# Get 100-year wind data
wind_100yr = ds.wind_100yr

print(f"\n100-year Return Period Wind Speed Statistics:")
print(f"  Max: {float(wind_100yr.max()):.1f} m/s ({float(wind_100yr.max())*3.6:.1f} km/h)")
print(f"  Mean: {float(wind_100yr.mean()):.1f} m/s")
print(f"  Grid cells with winds: {int((wind_100yr > 0).sum())}")

# Create visualization
fig, ax = plt.subplots(figsize=(12, 8))

# Plot wind hazard map
im = wind_100yr.plot(ax=ax, cmap='YlOrRd',
                     cbar_kwargs={'label': 'Wind Speed (m/s)'})

# Add Brisbane marker
brisbane_lon = 153.03
brisbane_lat = -27.47
ax.plot(brisbane_lon, brisbane_lat, 'b*', markersize=20,
        label='Brisbane', markeredgecolor='white', markeredgewidth=1)

# Add wind speed categories
categories = [
    (33, 'Cat 1 (119 km/h)'),
    (43, 'Cat 2 (155 km/h)'),
    (50, 'Cat 3 (180 km/h)'),
    (58, 'Cat 4 (209 km/h)'),
]

for speed, label in categories:
    ax.contour(wind_100yr.lon, wind_100yr.lat, wind_100yr,
              levels=[speed], colors='black', linewidths=0.5, alpha=0.5)

ax.set_xlabel('Longitude (°E)', fontsize=12)
ax.set_ylabel('Latitude (°S)', fontsize=12)
ax.set_title('Brisbane Region: 100-Year Return Period Wind Speed\n' +
            'Based on IRIS Tropical Cyclone Model (100 synthetic years)',
            fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hazard_maps_brisbane/brisbane_100yr_wind_map.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Map saved to: hazard_maps_brisbane/brisbane_100yr_wind_map.png")

# Print location-specific values
print(f"\nWind speed at Brisbane (approx {brisbane_lon}°E, {brisbane_lat}°S):")
brisbane_wind = wind_100yr.sel(lon=brisbane_lon, lat=brisbane_lat, method='nearest')
print(f"  100-year return period: {float(brisbane_wind):.1f} m/s ({float(brisbane_wind)*3.6:.1f} km/h)")

# Category classification
if brisbane_wind >= 70:
    cat = "Category 5"
elif brisbane_wind >= 58:
    cat = "Category 4"
elif brisbane_wind >= 50:
    cat = "Category 3"
elif brisbane_wind >= 43:
    cat = "Category 2"
elif brisbane_wind >= 33:
    cat = "Category 1"
else:
    cat = "Below Cat 1"

print(f"  Saffir-Simpson: {cat}")

plt.close()

print("\n" + "=" * 50)
print("SUCCESS! Brisbane wind hazard map generated.")
