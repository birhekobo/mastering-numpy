#import "../macros.typ": code-block

== Capstone Overview
This chapter ties together all concepts into a complete remote sensing data analysis pipeline.

== Example: Vegetation Health Monitoring

=== Step 1: Load and Explore
```python
import numpy as np
ndvi = np.load('ndvi_timeseries.npy')
land_cover = np.load('ndvi_landcover.npy')
print(f"Shape: {ndvi.shape}, Range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")
```

=== Step 2: Zonal Statistics
```python
for cls in range(5):
    mask = land_cover == cls
    class_mean = ndvi[:, mask].mean()
    print(f"Class {cls}: {class_mean:.3f}")
```

=== Step 3: Phenology
Define SOS, POS, EOS, LOS using threshold method on annual climatology.

=== Step 4: Anomaly Detection
```python
clim = ndvi.reshape(3, 12, *ndvi.shape[1:]).mean(axis=0)
anomalies = ndvi - clim[np.arange(36) % 12]
drought = anomalies.mean(axis=(1, 2)) < -0.1
```

=== Step 5: Trend Analysis
```python
n = ndvi.shape[0]
X = np.column_stack([np.ones(n), np.arange(n)])
trend_map = np.zeros(ndvi.shape[1:])
# Per-pixel linear regression
```

=== Step 6: Visualization
Create a 9-panel dashboard showing mean NDVI, phenology metrics, trend, and field-level time series.

== Best Practices
1. *Set random seeds* for reproducibility
2. *Use vectorization* over Python loops
3. *Handle NaN* values explicitly
4. *Save intermediate arrays* with `np.save`
5. *Document all parameters* in a config dict
6. *Validate shapes* before operations
7. *Profile code* to identify bottlenecks

== Typical Workflow
`Data Loading → Cleaning → Analysis → Modeling → Visualization → Reporting`
