---
title: "Project 08 — Hydrological Data Analysis"
---

# Project 08: Hydrological Data Analysis

## Overview

Build a complete hydrological analysis system: generate synthetic rainfall and elevation data, implement the D8 flow accumulation algorithm, delineate watersheds, model rainfall-runoff using a linear reservoir, and perform flood frequency analysis by fitting a Gumbel distribution to annual maxima.

```{admonition} Real-World Context
:class: note
Digital Elevation Model (DEM) hydrologic preprocessing is standard in GIS platforms (ArcGIS Hydrology Toolkit, SAGA GIS, GRASS). The D8 algorithm (O'Callaghan & Mark, 1984) remains the most widely used single-flow-direction method. Flood frequency analysis following the Gumbel or Generalized Extreme Value (GEV) distribution is mandated by many national flood risk agencies (e.g., FEMA in the US, EA in the UK).
```

## Learning Objectives

- Generate realistic synthetic DEM and hourly rainfall data
- Implement the D8 flow direction and flow accumulation algorithms
- Extract stream networks using a flow accumulation threshold
- Delineate watershed boundaries for user-specified outlet points
- Generate synthetic streamflow via a linear reservoir rainfall-runoff model
- Compute the flow duration curve and low-flow statistics (Q95, Q70)
- Fit a Gumbel distribution to annual maxima for flood frequency estimation

## Dataset Description

Synthetic 200×200 DEM with embedded topographic features (ridge, valley, depression) and one year of hourly rainfall data (8760 hours).

```python
import numpy as np

rng = np.random.default_rng(seed=42)

size = 200

# Generate DEM
x = np.linspace(0, 3 * np.pi, size)
y = np.linspace(0, 3 * np.pi, size)
X, Y = np.meshgrid(x, y, indexing="ij")

dem = (100 * np.sin(X / 2) * np.cos(Y / 3)
       + 50 * np.exp(-((X - 4) ** 2 + (Y - 5) ** 2) / 2)
       - 30 * np.exp(-((X - 6) ** 2 + (Y - 3) ** 2) / 1.5))

# Ensure positive elevation, minimum 10 m
dem = dem - dem.min() + 10

# Add a valley feature
valley = -20 * np.exp(-((X - 2) ** 2 + (Y - 7) ** 2) / 0.8)
dem = dem + valley

# Generate hourly rainfall (1 year = 8760 hours)
n_hours = 8760
rainfall = np.zeros(n_hours)
rain_hours = rng.random(n_hours) < 0.08
rainfall[rain_hours] = rng.exponential(5, rain_hours.sum())

# Add a large storm event (hours 4000-4050)
storm_mask = np.arange(n_hours)
storm_peak = 20 * np.exp(-((storm_mask - 4025) ** 2) / 100)
rainfall[storm_mask] = rainfall[storm_mask] + storm_peak * rng.uniform(0.8, 1.2, n_hours)

np.save("../../datasets/hydrological/dem.npy", dem)
np.save("../../datasets/hydrological/rainfall_hourly.npy", rainfall)

print(f"DEM: {dem.shape}, range [{dem.min():.1f}, {dem.max():.1f}] m")
print(f"Rainfall total: {rainfall.sum():.0f} mm/yr")
print(f"Max hourly intensity: {rainfall.max():.1f} mm/hr")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Explore Data

```python
import numpy as np

dem = np.load("../../datasets/hydrological/dem.npy")
rainfall = np.load("../../datasets/hydrological/rainfall_hourly.npy")

n_rows, n_cols = dem.shape
n_hours = len(rainfall)

print(f"DEM: {n_rows}x{n_cols}")
print(f"Elevation range: [{dem.min():.1f}, {dem.max():.1f}] m")

# Basic terrain statistics
dy, dx = np.gradient(dem, 30, 30)
slope = np.arctan(np.sqrt(dx**2 + dy**2))
print(f"Mean slope: {np.rad2deg(slope).mean():.1f}°")

# Rainfall summary
daily_rain = rainfall.reshape(-1, 24).sum(axis=1)
print(f"Daily rainfall: mean={daily_rain.mean():.1f}, max={daily_rain.max():.1f} mm/day")
print(f"Rain days (>1 mm): {(daily_rain > 1).sum()} days")
```

### Step 2: Compute Flow Direction (D8 Algorithm)

The D8 algorithm assigns each cell a flow direction to the steepest downslope neighbour.

```python
def flow_direction_d8(dem):
    """Compute D8 flow direction. Returns direction code (0-7) and slope."""
    h, w = dem.shape
    direction = np.zeros((h, w), dtype=np.uint8)
    slope_pct = np.zeros((h, w))

    # D8 neighbour offsets: E, SE, S, SW, W, NW, N, NE
    dr = [0, 1, 1, 1, 0, -1, -1, -1]
    dc = [1, 1, 0, -1, -1, -1, 0, 1]
    dist = [1, np.sqrt(2), 1, np.sqrt(2), 1, np.sqrt(2), 1, np.sqrt(2)]

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            max_slope = 0
            best_dir = 0
            for d in range(8):
                ni, nj = i + dr[d], j + dc[d]
                drop = dem[i, j] - dem[ni, nj]
                if drop > 0:
                    s = drop / (30 * dist[d])
                    if s > max_slope:
                        max_slope = s
                        best_dir = d
            direction[i, j] = best_dir
            slope_pct[i, j] = max_slope * 100

    return direction, slope_pct

# Compute on a decimated DEM for speed, then interpolate
dem_small = dem[::2, ::2]
flow_dir, slope_pct = flow_direction_d8(dem_small)

# Direction codes: 0=E, 1=SE, 2=S, 3=SW, 4=W, 5=NW, 6=N, 7=NE
dir_names = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
unique_dirs = np.unique(flow_dir)
print(f"Flow directions present: {[dir_names[d] for d in unique_dirs]}")
```

### Step 3: Compute Flow Accumulation

Flow accumulation counts the number of upstream cells draining into each cell.

```python
def flow_accumulation_d8(dem):
    """Compute flow accumulation using recursive uphill processing."""
    h, w = dem.shape
    acc = np.ones((h, w), dtype=np.float64)

    dr = [0, 1, 1, 1, 0, -1, -1, -1]
    dc = [1, 1, 0, -1, -1, -1, 0, 1]

    # Process cells in descending elevation order
    flat = dem.ravel()
    order = np.argsort(flat)[::-1]
    rows, cols = np.unravel_index(order, (h, w))

    for idx in range(len(rows)):
        r, c = rows[idx], cols[idx]
        val = dem[r, c]
        for d in range(8):
            nr, nc = r + dr[d], c + dc[d]
            if 0 <= nr < h and 0 <= nc < w:
                if dem[nr, nc] > val:
                    acc[nr, nc] += acc[r, c]

    return acc

flow_acc = flow_accumulation_d8(dem_small)
print(f"Flow accumulation range: [{flow_acc.min():.0f}, {flow_acc.max():.0f}] cells")

# Cells with high accumulation (potential streams)
stream_threshold = 50
streams = flow_acc > stream_threshold
print(f"Stream cells (acc > {stream_threshold}): {streams.sum()} ({streams.mean() * 100:.1f}%)")
```

### Step 4: Extract Stream Network and Order

Apply a threshold to the flow accumulation grid and compute Strahler stream order.

```python
def extract_stream_network(flow_acc, threshold=50):
    """Extract binary stream network from flow accumulation."""
    return flow_acc >= threshold

def strahler_order(flow_dir, streams):
    """Assign Strahler order to stream network cells."""
    h, w = flow_dir.shape
    order = np.zeros((h, w), dtype=np.int32)

    dr = [0, 1, 1, 1, 0, -1, -1, -1]
    dc = [1, 1, 0, -1, -1, -1, 0, 1]

    # Upstream neighbours for each direction
    up_dr = [-dr[d] for d in range(8)]
    up_dc = [-dc[d] for d in range(8)]

    sorted_cells = np.argsort(flow_acc.ravel())[::-1]
    rows, cols = np.unravel_index(sorted_cells, (h, w))

    for idx in range(len(rows)):
        r, c = rows[idx], cols[idx]
        if not streams[r, c]:
            continue
        upstream_orders = []
        for d in range(8):
            nr, nc = r + up_dr[d], c + up_dc[d]
            if 0 <= nr < h and 0 <= nc < w:
                if streams[nr, nc]:
                    # Check if this neighbour flows into current cell
                    if flow_dir[nr, nc] == d:
                        upstream_orders.append(order[nr, nc])

        if not upstream_orders:
            order[r, c] = 1
        else:
            max_order = max(upstream_orders)
            count_max = sum(1 for o in upstream_orders if o == max_order)
            order[r, c] = max_order + (1 if count_max >= 2 else 0)

    return order

stream_mask = extract_stream_network(flow_acc, threshold=50)
stream_order = strahler_order(flow_dir, stream_mask)

print(f"Stream orders present: {np.unique(stream_order[stream_order > 0])}")
print(f"1st order streams: {(stream_order == 1).sum()} cells")
```

### Step 5: Delineate Watershed

Identify the watershed draining to a user-specified outlet point.

```python
def delineate_watershed(flow_dir, outlet_row, outlet_col):
    """Delineate watershed by tracing uphill from outlet."""
    h, w = flow_dir.shape
    watershed = np.zeros((h, w), dtype=bool)

    dr = [0, 1, 1, 1, 0, -1, -1, -1]
    dc = [1, 1, 0, -1, -1, -1, 0, 1]

    # Stack for BFS
    stack = [(outlet_row, outlet_col)]
    watershed[outlet_row, outlet_col] = True

    while stack:
        r, c = stack.pop()
        for d in range(8):
            nr, nc = r + dr[d], c + dc[d]
            if 0 <= nr < h and 0 <= nc < w and not watershed[nr, nc]:
                # Check if this neighbour flows into current cell
                if flow_dir[nr, nc] == d:
                    watershed[nr, nc] = True
                    stack.append((nr, nc))

    return watershed

# Define outlet at the lowest point on the DEM edge
edge_cells = [(r, c) for r in range(dem_small.shape[0])
              for c in [0, dem_small.shape[1] - 1]]
edge_cells += [(r, c) for c in range(dem_small.shape[1])
               for r in [0, dem_small.shape[0] - 1]]
edge_elev = [dem_small[r, c] for r, c in edge_cells]
outlet = edge_cells[np.argmin(edge_elev)]

outlet_r, outlet_c = outlet
watershed = delineate_watershed(flow_dir, outlet_r, outlet_c)
print(f"Outlet: ({outlet_r}, {outlet_c}), elevation: {dem_small[outlet_r, outlet_c]:.1f} m")
print(f"Watershed area: {watershed.sum()} cells "
      f"({watershed.sum() * 0.0036:.2f} km² at 60 m resolution)")
```

### Step 6: Rainfall-Runoff Model (Linear Reservoir)

Generate daily streamflow from hourly rainfall using a simple linear reservoir.

```python
def linear_reservoir_model(rainfall_hourly, area_km2=10, storage_coeff=0.3):
    """Simulate streamflow using a linear reservoir model.

    Parameters
    ----------
    rainfall_hourly : array, shape (n_hours,)
    area_km2 : float, catchment area
    storage_coeff : float, reservoir discharge coefficient

    Returns
    -------
    flow : array, shape (n_hours,)
    """
    n = len(rainfall_hourly)
    flow = np.zeros(n)
    storage = 0.0

    # Convert rainfall (mm/hr) to inflow volume (m³/hr)
    # 1 mm over 1 km² = 1000 m³
    inflow_per_mm = area_km2 * 1000  # m³/mm

    for t in range(n):
        inflow = rainfall_hourly[t] * inflow_per_mm
        storage += inflow
        outflow = storage_coeff * storage
        storage -= outflow
        flow[t] = outflow  # m³/hr

    return flow

catchment_area_km2 = watershed.sum() * 0.0036  # 60m resolution
daily_flow_m3h = linear_reservoir_model(rainfall)

# Convert to daily mean flow (m³/s)
daily_flow = daily_flow_m3h.reshape(-1, 24).mean(axis=1) / 3600

print(f"Catchment area: {catchment_area_km2:.2f} km²")
print(f"Mean daily flow: {daily_flow.mean():.1f} m³/s")
print(f"Peak daily flow: {daily_flow.max():.1f} m³/s")
```

### Step 7: Flow Duration Curve

Sort daily flows in descending order to produce the flow duration curve.

```python
# Sort flows descending
sorted_flow = np.sort(daily_flow)[::-1]

# Exceedance probability (percent)
n_days = len(sorted_flow)
exceedance = np.arange(1, n_days + 1) / (n_days + 1) * 100

# Flow percentiles
flow_q5 = sorted_flow[np.searchsorted(exceedance, 5)]    # Q5 (high flow)
flow_q50 = sorted_flow[np.searchsorted(exceedance, 50)]  # Median
flow_q95 = sorted_flow[np.searchsorted(exceedance, 95)]  # Q95 (low flow)

print(f"\nFlow Duration Curve Statistics:")
print(f"  Q5  (high flow): {flow_q5:.2f} m³/s")
print(f"  Q50 (median):    {flow_q50:.2f} m³/s")
print(f"  Q95 (low flow):  {flow_q95:.2f} m³/s")
print(f"  Baseflow index (Q95/Q50): {flow_q95 / (flow_q50 + 1e-10):.3f}")

# Number of days flow exceeds a threshold
print(f"  Days > 5 m³/s: {(daily_flow > 5).sum()} days")
print(f"  Days < 0.5 m³/s: {(daily_flow < 0.5).sum()} days")
```

### Step 8: Flood Frequency Analysis — Annual Maxima

Extract annual maximum flows and fit a Gumbel distribution for flood return periods.

```python
# Reshape to 365-day years (1 year of data, split into monthly blocks)
n_years = n_hours // (365 * 24)
yearly_flow = daily_flow[:365 * n_years].reshape(n_years, 365)

# Annual maxima (use monthly maxima as surrogate for multi-year analysis)
monthly_max = np.array([
    daily_flow[m * 30:(m + 1) * 30].max()
    for m in range(len(daily_flow) // 30)
])

print(f"Number of monthly maxima: {len(monthly_max)}")
print(f"Max monthly flow: {monthly_max.max():.2f} m³/s")
print(f"Mean monthly max: {monthly_max.mean():.2f} m³/s")

# Gumbel distribution fitting (Method of Moments)
def gumbel_fit(annual_max):
    """Fit Gumbel distribution using method of moments."""
    mu = annual_max.mean()
    sigma = annual_max.std(ddof=1)
    # Gumbel parameters
    beta = sigma * np.sqrt(6) / np.pi
    xi = mu - 0.5772 * beta
    return xi, beta

def gumbel_return_period(xi, beta, t_years):
    """Compute flood magnitude for a given return period."""
    # Reduced variate: y = -ln(-ln(1 - 1/T))
    y = -np.log(-np.log(1 - 1 / np.array(t_years)))
    return xi + beta * y

xi, beta = gumbel_fit(monthly_max)

return_periods = [2, 5, 10, 25, 50, 100]
flood_levels = gumbel_return_period(xi, beta, return_periods)

print(f"\nFlood Frequency Analysis (Gumbel):")
print(f"  Location parameter (xi): {xi:.2f}")
print(f"  Scale parameter (beta):  {beta:.2f}")
print(f"\n  {'Return Period (yr)':>20s}  {'Flood Level (m³/s)':>18s}")
print(f"  {'-' * 42}")
for T, Q in zip(return_periods, flood_levels):
    print(f"  {T:>18d}  {Q:>18.2f}")
```

### Step 9: Topographic Wetness Index (TWI)

Compute TWI = ln(upslope_area / tan(slope)), a commonly used hydrologic index.

```python
# Compute TWI for the full-resolution DEM
def topographic_wetness_index(dem, cellsize=30):
    """Compute Topographic Wetness Index (TWI)."""
    # Specific catchment area (flow accumulation * cell area)
    acc = flow_accumulation_d8(dem)
    sca = acc * cellsize

    # Slope in radians
    dy, dx = np.gradient(dem, cellsize, cellsize)
    slope = np.arctan(np.sqrt(dx**2 + dy**2))

    # TWI = ln(SCA / tan(slope))
    # Avoid division by zero
    tan_slope = np.tan(slope)
    tan_slope = np.maximum(tan_slope, 0.001)

    twi = np.log(sca / tan_slope)
    twi[acc <= 1] = twi[acc > 1].min()  # flat areas
    return twi

twi = topographic_wetness_index(dem[::2, ::2])

print(f"TWI range: [{twi.min():.1f}, {twi.max():.1f}]")
print(f"Wet areas (TWI > 10): {(twi > 10).mean() * 100:.1f}%")
```

### Step 10: Export Hydrological Report

```python
def export_hydrological_report():
    lines = ["=" * 60,
             "HYDROLOGICAL ANALYSIS REPORT",
             "=" * 60,
             f"DEM grid: {n_rows}x{n_cols} at 30 m resolution",
             f"Catchment area: {catchment_area_km2:.2f} km²",
             f"Analysis period: 1 year ({n_hours} hours)",
             ""]

    lines.append("1. TERRAIN ANALYSIS")
    lines.append(f"   Elevation: {dem.min():.1f} - {dem.max():.1f} m")
    lines.append(f"   Mean slope: {np.rad2deg(slope).mean():.1f}°")
    lines.append(f"   Max flow accumulation: {flow_acc.max():.0f} cells")
    lines.append(f"   Stream density: {stream_mask.mean() * 100:.1f}%")

    lines.append(f"\n2. RAINFALL ANALYSIS")
    lines.append(f"   Total rainfall: {rainfall.sum():.0f} mm")
    lines.append(f"   Max intensity: {rainfall.max():.1f} mm/hr")
    lines.append(f"   Rain hours: {(rainfall > 0).sum()} ({ (rainfall > 0).sum() / n_hours * 100:.1f}%)")

    lines.append(f"\n3. STREAMFLOW STATISTICS")
    lines.append(f"   Mean flow: {daily_flow.mean():.2f} m³/s")
    lines.append(f"   Peak flow: {daily_flow.max():.2f} m³/s")
    lines.append(f"   Q5: {flow_q5:.2f}, Q50: {flow_q50:.2f}, Q95: {flow_q95:.2f} m³/s")

    lines.append(f"\n4. FLOOD FREQUENCY ANALYSIS (GUMBEL)")
    for T, Q in zip(return_periods, flood_levels):
        lines.append(f"   {T:>3d}-year flood: {Q:.1f} m³/s")

    lines.append(f"\n5. TOPOGRAPHIC WETNESS INDEX")
    lines.append(f"   TWI range: [{twi.min():.1f}, {twi.max():.1f}]")
    lines.append(f"   Very wet (TWI > 12): {(twi > 12).mean() * 100:.1f}%")

    lines.append("=" * 60)
    print("\n".join(lines))

export_hydrological_report()
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **DEM Hillshade** | Shaded relief map with sun azimuth 315°, altitude 45° |
| **Flow Direction Map** | Colour-coded D8 direction grid (8 cardinal/intercardinal) |
| **Flow Accumulation Map** | Log-transformed accumulation with stream network overlay |
| **Stream Order Map** | Strahler order coloured from blue (1st) to red (higher) |
| **Watershed Boundary** | Delineated catchment boundary overlaid on DEM |
| **Rainfall Hyetograph** | Hourly rainfall intensity time series with storm event highlighted |
| **Flow Duration Curve** | Semi-log plot of daily flow vs exceedance probability |
| **Flood Frequency Curve** | Gumbel reduced variate plot with fitted distribution and confidence bands |
| **TWI Map** | Topographic Wetness Index classified into wetness classes |

## Extension Ideas

1. **Full D8-Infinity Algorithm**: Replace D8 with D∞ (Tarboton, 1997) for proportional flow partitioning across multiple downslope neighbours.
2. **NRCS Curve Number Method**: Estimate runoff from rainfall using the SCS Curve Number approach based on land cover and soil type.
3. **Multi-Year Analysis**: Extend to multiple years of rainfall data using a stochastic weather generator to produce synthetic long records.
4. **Kinematic Wave Routing**: Replace the linear reservoir with a kinematic wave model for more realistic flood hydrograph prediction.
5. **Groundwater Recharge Estimation**: Compute recharge using a water balance approach: R = P - ET - Q (with ET estimated from temperature).
6. **Hydrological Sensitivity Analysis**: Assess how flow accumulation and watershed boundaries change with varying DEM resolution.
7. **Palmer Drought Severity Index (PDSI)**: Implement a simplified PDSI calculation using the multi-layer soil moisture accounting framework.

## References

- O'Callaghan, J.F. & Mark, D.M. (1984) "The extraction of drainage networks from digital elevation data." *Computer Vision, Graphics, and Image Processing* 28(3):323–344
- Tarboton, D.G. (1997) "A new method for the determination of flow directions and upslope areas in grid digital elevation models." *Water Resources Research* 33(2):309–319
- Beven, K.J. & Kirkby, M.J. (1979) "A physically based, variable contributing area model of basin hydrology." *Hydrological Sciences Bulletin* 24(1):43–69
- Gumbel, E.J. (1941) "The return period of flood flows." *The Annals of Mathematical Statistics* 12(2):163–190
- Chow, V.T., Maidment, D.R. & Mays, L.W. (1988) *Applied Hydrology*. McGraw-Hill.
