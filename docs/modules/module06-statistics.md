---
title: "Module 6: Statistics with NumPy"
---

# Module 6: Statistics with NumPy

## Learning Objectives

- [ ] Compute central tendency measures: mean, median, and mode using NumPy functions
- [ ] Calculate variance, standard deviation, and understand their relationship
- [ ] Determine percentiles and quantiles for distribution analysis
- [ ] Find min, max, and range of datasets
- [ ] Compute and interpret correlation and covariance matrices
- [ ] Measure skewness and kurtosis for distribution shape analysis
- [ ] Implement moving averages and rolling statistics
- [ ] Analyze real-world climate and rainfall data using descriptive statistics

---

## Introduction to NumPy Statistics

NumPy provides a comprehensive suite of statistical functions that operate efficiently on entire arrays. These functions are **vectorized** — implemented in C and Fortran — making them orders of magnitude faster than writing custom Python loops.

```{admonition} note
:class: note
All NumPy statistical functions accept an `axis` parameter, allowing you to compute statistics along specific dimensions. This is crucial for multi-dimensional data like climate records with spatial and temporal axes.
```

Let's set up our environment and create some synthetic climate data that we'll use throughout this module:

```python
import numpy as np

# Set seed for reproducibility
rng = np.random.default_rng(42)

# Generate synthetic daily temperature data (°C)
# Shape: (5 years, 12 months, 30 days) — mimicking a climate record
n_years, n_months, n_days = 5, 12, 30
temps = rng.normal(loc=15, scale=10, size=(n_years, n_months, n_days))

# Add seasonal pattern: warmer in summer (months 6-8), colder in winter (months 12-2)
seasonal_offset = np.arange(1, 13)  # months 1..12
seasonal_effect = 12 * np.sin((seasonal_offset - 1) * 2 * np.pi / 12)
temps += seasonal_effect[np.newaxis, :, np.newaxis]

print(f"Temperature array shape: {temps.shape}")
print(f"Mean temperature: {np.mean(temps):.2f}°C")
print(f"Temperature range: [{np.min(temps):.2f}, {np.max(temps):.2f}]°C")
```

```{admonition} tip
:class: tip
When working with real-world data, always inspect the shape and basic statistics first. This catches data loading errors and gives you an intuition for the distribution before deeper analysis.
```

---

## Central Tendency

### Mean — `np.mean`

The arithmetic mean is the sum of all values divided by the count. For a sample $x_1, x_2, \ldots, x_n$:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

```python
# Global mean
global_mean = np.mean(temps)
print(f"Global mean temperature: {global_mean:.2f}°C")

# Mean along specific axes
mean_per_month = np.mean(temps, axis=(0, 2))  # average over years and days
print(f"Mean temperature per month: {mean_per_month}")

# Mean per year
mean_per_year = np.mean(temps, axis=(1, 2))
print(f"Mean temperature per year: {mean_per_year}")
```

### Handling `nan` Values

Real datasets often contain missing values. Use `np.nanmean` to compute the mean while ignoring `NaN`s:

```python
# Introduce some missing values
temps_with_nan = temps.copy()
temps_with_nan[0, 0, :] = np.nan  # corrupt first month of first year

# WRONG — returns nan
bad_mean = np.mean(temps_with_nan)

# RIGHT — ignores nan values
good_mean = np.nanmean(temps_with_nan)
print(f"Mean with nan removed: {good_mean:.2f}°C")
```

### Median — `np.median`

The median is the middle value when data is sorted. It is **robust to outliers** — unlike the mean, extreme values do not affect it.

For an odd number of sorted observations $x_{(1)}, x_{(2)}, \ldots, x_{(n)}$:

$$
\text{median} = x_{((n+1)/2)}
$$

For an even number:

$$
\text{median} = \frac{x_{(n/2)} + x_{(n/2 + 1)}}{2}
$$

```python
# Global median
global_median = np.median(temps)
print(f"Global median temperature: {global_median:.2f}°C")

# Compare mean vs median — skewness indicator
print(f"Mean - Median difference: {global_mean - global_median:.2f}")

# Median per location (month)
median_per_month = np.median(temps, axis=(0, 2))
print(f"Median temperature per month: {median_per_month}")
```

```{admonition} warning
:class: warning
When your data contains outliers (e.g., sensor errors, extreme weather events), the median is often a better measure of "typical" values than the mean. Compare both before drawing conclusions.
```

### Mode — `np.unique` + `argmax`

NumPy does not have a built-in `mode` function. You can compute the mode using `np.unique` with `return_counts=True`:

```python
def mode(arr):
    """Compute the mode(s) of a 1D array."""
    unique_values, counts = np.unique(arr, return_counts=True)
    max_count = counts.max()
    modes = unique_values[counts == max_count]
    return modes, max_count

# Round temperatures to integers for discrete mode calculation
temp_rounded = np.round(temps.flatten())

modes, count = mode(temp_rounded)
print(f"Most common temperature(s): {modes}")
print(f"Frequency: {count} out of {temp_rounded.size}")
```

```{admonition} tip
:class: tip
For continuous data, the mode is rarely meaningful because values rarely repeat exactly. Consider **binning** the data first using `np.digitize()` or `np.histogram()` before computing the mode.
```

---

## Variance and Standard Deviation

### Variance — `np.var`

Variance measures the spread of data points around the mean. The **population variance** is:

$$
\sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2
$$

The **sample variance** (unbiased estimator) uses $n-1$ in the denominator:

$$
s^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2
$$

```python
# Population variance (ddof=0)
pop_var = np.var(temps)
print(f"Population variance: {pop_var:.4f}")

# Sample variance (ddof=1)
sample_var = np.var(temps, ddof=1)
print(f"Sample variance: {sample_var:.4f}")

# Variance per month
var_per_month = np.var(temps, axis=(0, 2))
print(f"Variance per month: {var_per_month}")
```

### Standard Deviation — `np.std`

Standard deviation is the square root of variance, returning to the original units:

$$
\sigma = \sqrt{\sigma^2}
$$

```python
# Global standard deviation
global_std = np.std(temps)
print(f"Global std: {global_std:.2f}°C")

# 68-95-99.7 rule for normal-ish data
mean = np.mean(temps)
std = np.std(temps)
within_1σ = np.mean(np.abs(temps - mean) <= std)
within_2σ = np.mean(np.abs(temps - mean) <= 2 * std)
within_3σ = np.mean(np.abs(temps - mean) <= 3 * std)

print(f"Within 1σ: {within_1σ:.1%}")
print(f"Within 2σ: {within_2σ:.1%}")
print(f"Within 3σ: {within_3σ:.1%}")
```

```{admonition} note
:class: note
The `ddof` parameter controls the denominator. Use `ddof=0` for population statistics (entire dataset) and `ddof=1` for sample statistics (estimating from a subset). In climate science, `ddof=1` is standard when analyzing a sample of years.
```

---

## Percentiles and Quantiles

### Percentiles — `np.percentile`

Percentiles indicate the value below which a given percentage of data falls. The $p$-th percentile is the value $P_p$ such that:

$$
P(X \leq P_p) = \frac{p}{100}
$$

```python
# Key percentiles
percentiles = [0, 25, 50, 75, 100]
p_values = np.percentile(temps, percentiles)

print("Temperature percentiles:")
for p, val in zip(percentiles, p_values):
    print(f"  {p:3d}th: {val:.2f}°C")

# Interquartile range (IQR)
q75, q25 = np.percentile(temps, [75, 25])
iqr = q75 - q25
print(f"\nIQR: {iqr:.2f}°C")
```

### Quantiles — `np.quantile`

Quantiles are the same as percentiles but expressed as fractions (0 to 1):

```python
# Deciles (10 equally spaced quantiles)
deciles = np.quantile(temps, np.linspace(0, 1, 11))
print("Deciles:", deciles)
```

```{admonition} tip
:class: tip
Use percentiles for **outlier detection** with the Tukey method: flag values below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$ as potential outliers.
```

---

## Min, Max, and Range

```python
# Global min, max
t_min = np.min(temps)
t_max = np.max(temps)
t_range = t_max - t_min
print(f"Min: {t_min:.2f}, Max: {t_max:.2f}, Range: {t_range:.2f}")

# Min and max along axes
monthly_mins = np.min(temps, axis=(0, 2))
monthly_maxs = np.max(temps, axis=(0, 2))
monthly_ranges = monthly_maxs - monthly_mins

# Find location of extreme values
flat_idx_min = np.argmin(temps)
flat_idx_max = np.argmax(temps)
min_location = np.unravel_index(flat_idx_min, temps.shape)
max_location = np.unravel_index(flat_idx_max, temps.shape)
print(f"Coldest: year={min_location[0]}, month={min_location[1]}, day={min_location[2]}")
print(f"Hottest: year={max_location[0]}, month={max_location[1]}, day={max_location[2]}")
```

### `np.ptp` — Peak-to-Peak

```python
# Range along axes
monthly_ptp = np.ptp(temps, axis=(0, 2))
print(f"Monthly temperature ranges: {monthly_ptp}")
```

---

## Correlation and Covariance

### Covariance — `np.cov`

Covariance measures how two variables vary together. For variables $X$ and $Y$ with means $\bar{x}$ and $\bar{y}$:

$$
\text{cov}(X, Y) = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})
$$

The covariance matrix $\Sigma$ contains variances on the diagonal and covariances off-diagonal:

$$
\Sigma = \begin{bmatrix}
\text{var}(X) & \text{cov}(X, Y) \\
\text{cov}(Y, X) & \text{var}(Y)
\end{bmatrix}
```

```python
# Create synthetic variables: temperature and precipitation
precip = rng.exponential(scale=5, size=temps.shape)  # mm/day

# Reshape to 2D (samples x features) for cov/corr
temps_flat = temps.reshape(-1)
precip_flat = precip.reshape(-1)

# Covariance matrix
cov_matrix = np.cov(temps_flat, precip_flat)
print("Covariance matrix:")
print(f"            Temp     Precip")
print(f"Temp    {cov_matrix[0,0]:8.2f}  {cov_matrix[0,1]:8.2f}")
print(f"Precip  {cov_matrix[1,0]:8.2f}  {cov_matrix[1,1]:8.2f}")
```

```{admonition} warning
:class: warning
Covariance values depend on the units of measurement, making them difficult to interpret directly. A covariance of 10 could be large or tiny depending on the scale of your data. Always pair covariance with **correlation** for interpretability.
```

### Correlation — `np.corrcoef`

Pearson correlation coefficient standardizes covariance to the range $[-1, 1]$:

$$
r_{XY} = \frac{\text{cov}(X, Y)}{\sigma_X \sigma_Y}
$$

```python
# Correlation matrix
corr_matrix = np.corrcoef(temps_flat, precip_flat)
print(f"Correlation coefficient: {corr_matrix[0,1]:.4f}")
print(f"Strength: ", end="")
if abs(corr_matrix[0,1]) >= 0.7:
    print("Strong")
elif abs(corr_matrix[0,1]) >= 0.4:
    print("Moderate")
else:
    print("Weak")

# Correlation between months (seasonal correlation)
monthly_temps = temps.mean(axis=2)  # mean daily temp per month
month_corr = np.corrcoef(monthly_temps.T)
print(f"\nMonth-to-month correlation shape: {month_corr.shape}")

# Find most correlated months
corr_upper = np.triu(month_corr, k=1)
max_corr_idx = np.unravel_index(np.argmax(corr_upper), corr_upper.shape)
print(f"Most correlated months: {max_corr_idx[0]+1} and {max_corr_idx[1]+1}")
```

```{admonition} tip
:class: tip
Correlation does **not** imply causation. A high correlation between ice cream sales and drowning deaths doesn't mean ice cream causes drowning — both are driven by the confounding variable of summer heat.
```

---

## Skewness and Kurtosis

### Skewness

Skewness measures the asymmetry of a distribution. NumPy does not provide skewness directly, but we can compute it:

$$
\gamma_1 = \frac{\frac{1}{n} \sum (x_i - \bar{x})^3}{\left(\frac{1}{n} \sum (x_i - \bar{x})^2\right)^{3/2}}
$$

- **Positive skew** (right-tailed): mean > median
- **Negative skew** (left-tailed): mean < median
- **Zero skew**: symmetric (e.g., normal distribution)

```python
def skewness(arr):
    """Compute sample skewness (adjusted for bias)."""
    n = arr.size
    mean = np.mean(arr)
    m2 = np.sum((arr - mean) ** 2) / n
    m3 = np.sum((arr - mean) ** 3) / n
    g1 = m3 / (m2 ** 1.5)
    # Bias adjustment
    g1 *= np.sqrt(n * (n - 1)) / (n - 2)
    return g1

skew = skewness(temps)
print(f"Temperature skewness: {skew:.4f}")

if skew > 0.5:
    print("Distribution is positively skewed (right tail)")
elif skew < -0.5:
    print("Distribution is negatively skewed (left tail)")
else:
    print("Distribution is approximately symmetric")
```

### Kurtosis

Kurtosis measures the "tailedness" of a distribution — how prone it is to extreme values:

$$
\beta_2 = \frac{\frac{1}{n} \sum (x_i - \bar{x})^4}{\left(\frac{1}{n} \sum (x_i - \bar{x})^2\right)^2}
$$

Excess kurtosis is $\beta_2 - 3$, so the normal distribution has excess kurtosis = 0.

```python
def kurtosis(arr, excess=True):
    """Compute kurtosis (Fisher excess by default)."""
    n = arr.size
    mean = np.mean(arr)
    m2 = np.sum((arr - mean) ** 2) / n
    m4 = np.sum((arr - mean) ** 4) / n
    k = m4 / (m2 ** 2)
    if excess:
        k -= 3
    return k

kurt = kurtosis(temps)
print(f"Excess kurtosis: {kurt:.4f}")

if kurt > 1:
    print("Leptokurtic (heavy tails, many outliers)")
elif kurt < -1:
    print("Platykurtic (light tails, few outliers)")
else:
    print("Mesokurtic (similar to normal distribution)")
```

```{admonition} warning
:class: warning
Skewness and kurtosis require large sample sizes ($n > 100$) for reliable estimates. For small datasets, bootstrap or Bayesian methods are more appropriate.
```

---

## Moving Averages and Rolling Statistics

Moving averages smooth time series data to reveal trends by averaging over a sliding window.

### Simple Moving Average (SMA)

```python
def moving_average(arr, window_size):
    """Compute simple moving average."""
    kernel = np.ones(window_size) / window_size
    return np.convolve(arr, kernel, mode='valid')

# Extract one year of daily temperatures
year1_temps = temps[0, :, :].flatten()  # 360 days

window = 30  # 30-day moving average
sma = moving_average(year1_temps, window)

# Pad to match original length
pad_before = window - 1
sma_padded = np.concatenate([
    np.full(pad_before, np.nan),
    sma
])

print(f"Original: {year1_temps.shape}, Smoothed: {sma_padded.shape}")
print(f"First 5 original:  {year1_temps[:5]}")
print(f"First 5 smoothed:  {sma_padded[:5]}")
```

### Using `np.convolve` for Rolling Statistics

```python
# Rolling standard deviation
def rolling_std(arr, window):
    """Compute rolling standard deviation."""
    # Squared mean minus mean of squares approach
    kernel = np.ones(window) / window
    mean = np.convolve(arr, kernel, mode='valid')
    mean_sq = np.convolve(arr ** 2, kernel, mode='valid')
    variance = mean_sq - mean ** 2
    variance = np.maximum(variance, 0)  # numerical stability
    return np.sqrt(variance)

rolling_volatility = rolling_std(year1_temps, 30)
print(f"Rolling volatility range: [{rolling_volatility.min():.2f}, {rolling_volatility.max():.2f}]")
```

### Exponential Moving Average (EMA)

EMA gives more weight to recent observations, making it more responsive to changes:

$$
\text{EMA}_t = \alpha \cdot x_t + (1 - \alpha) \cdot \text{EMA}_{t-1}
$$

where $\alpha = \frac{2}{\text{window} + 1}$.

```python
def exponential_moving_average(arr, alpha):
    """Compute exponential moving average."""
    ema = np.zeros_like(arr, dtype=np.float64)
    ema[0] = arr[0]
    for i in range(1, len(arr)):
        ema[i] = alpha * arr[i] + (1 - alpha) * ema[i - 1]
    return ema

alpha = 0.1  # ~19-day effective window
ema = exponential_moving_average(year1_temps, alpha)
```

```{tab} SMA vs EMA
```python
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(year1_temps, alpha=0.5, label='Daily')
plt.plot(sma_padded, label=f'SMA ({window}-day)')
plt.plot(ema, label=f'EMA (α={alpha})')
plt.legend()
plt.title('Moving Averages Comparison')
plt.show()
```
```

### Rolling Window with `np.lib.stride_tricks.sliding_window_view`

```{admonition} tip
:class: tip
In NumPy 1.20+, `sliding_window_view` provides an efficient zero-copy sliding window. We cover this in depth in Module 9, but it's worth mentioning here for rolling statistics.
```

---

## Project: Climate Data Statistics

Let's synthesize everything we've learned into a comprehensive climate analysis:

```python
def analyze_climate_data(temps, precip=None):
    """Comprehensive climate data analysis."""
    results = {}

    # Basic statistics
    results['mean'] = np.mean(temps)
    results['median'] = np.median(temps)
    results['std'] = np.std(temps)
    results['var'] = np.var(temps)
    results['min'] = np.min(temps)
    results['max'] = np.max(temps)
    results['range'] = np.ptp(temps)

    # Percentiles
    results['percentiles'] = {
        'q1': np.percentile(temps, 25),
        'q2': np.percentile(temps, 50),
        'q3': np.percentile(temps, 75),
        'iqr': np.percentile(temps, 75) - np.percentile(temps, 25),
    }

    # Monthly climatology
    results['monthly_mean'] = np.mean(temps, axis=(0, 2))
    results['monthly_std'] = np.std(temps, axis=(0, 2))

    # Yearly trends
    yearly_means = np.mean(temps, axis=(1, 2))
    results['yearly_trend'] = np.polyfit(
        np.arange(len(yearly_means)), yearly_means, 1
    )[0]
    results['warming_rate'] = results['yearly_trend']

    if precip is not None:
        temps_flat = temps.reshape(-1)
        precip_flat = precip.reshape(-1)
        results['temp_precip_corr'] = np.corrcoef(temps_flat, precip_flat)[0, 1]

    # Extreme event detection
    threshold_cold = np.percentile(temps, 5)
    threshold_hot = np.percentile(temps, 95)
    results['cold_days_pct'] = np.mean(temps < threshold_cold) * 100
    results['hot_days_pct'] = np.mean(temps > threshold_hot) * 100

    return results

# Run analysis
climate_stats = analyze_climate_data(temps, precip)

print("Climate Data Analysis Results")
print("=" * 40)
for key, value in climate_stats.items():
    if isinstance(value, dict):
        print(f"\n{key}:")
        for k, v in value.items():
            print(f"  {k}: {v:.2f}")
    elif isinstance(value, np.ndarray):
        print(f"\n{key}: {value}")
    else:
        print(f"{key}: {value:.4f}")
```

### Rainfall Analysis

```python
def analyze_rainfall(precip):
    """Analyze synthetic rainfall data."""
    results = {}

    # Annual precipitation totals
    annual_total = np.sum(precip, axis=(1, 2))
    results['annual_mean'] = np.mean(annual_total)
    results['annual_std'] = np.std(annual_total)

    # Wet vs dry season analysis
    monthly_total = np.sum(precip, axis=(0, 2))
    results['wettest_month'] = np.argmax(monthly_total) + 1
    results['driest_month'] = np.argmin(monthly_total) + 1

    # Extreme precipitation
    threshold_extreme = np.percentile(precip, 95)
    results['extreme_events_per_year'] = np.mean(
        np.sum(precip > threshold_extreme, axis=(1, 2))
    )

    # Dry spells (consecutive days with < 1mm)
    dry = precip < 1.0
    results['dry_spell_mean'] = np.mean(
        [np.max(np.diff(np.where(~d.flatten()))[np.diff(np.where(~d.flatten())) > 1])
         if np.any(d) else 0 for d in dry]
    )

    return results

rainfall_stats = analyze_rainfall(precip)
for key, value in rainfall_stats.items():
    print(f"{key}: {value:.2f}")
```

---

## Common Mistakes

### Mistake 1: Using `axis` Incorrectly

```python
# 3D array of shape (5, 12, 30)
arr = np.random.randn(5, 12, 30)

# WRONG — computes mean over all axes, not just years
bad = np.mean(arr, axis=0)
print(bad.shape)  # (12, 30) — collapsed year axis

# RIGHT — average over years AND days
good = np.mean(arr, axis=(0, 2))
print(good.shape)  # (12,) — one value per month
```

### Mistake 2: Confusing Population and Sample Variance

```python
data = np.random.randn(100)

# If this is a SAMPLE from a larger population, use ddof=1
sample_var = np.var(data, ddof=1)

# If this is the ENTIRE population, use ddof=0
pop_var = np.var(data, ddof=0)

print(f"Difference: {sample_var - pop_var:.6f}")
```

### Mistake 3: Not Handling NaN Values

```python
data = np.array([1.0, 2.0, np.nan, 4.0, 5.0])

# WRONG — returns nan
print(np.mean(data))   # nan

# WRONG — subtle bug, axis still affected
print(np.nanmean(data, axis=0))  # OK for 1D

# RIGHT — use nan-aware functions
print(np.nanmean(data))   # 3.0
print(np.nanstd(data))    # 1.58
```

### Mistake 4: Interpreting Correlation as Causation

```python
# Spurious correlation example
rng = np.random.default_rng(42)
x = np.arange(100)  # time
y1 = np.sin(x * 0.1) + rng.normal(0, 0.1, 100)  # temperature
y2 = np.cos(x * 0.1 + 0.5) + rng.normal(0, 0.1, 100)  # something unrelated

r = np.corrcoef(y1, y2)[0, 1]
print(f"Spurious correlation: {r:.4f}")  # May be high purely by chance!
```

---

## Performance Tips

1. **Use `axis` parameter instead of loops.** Computing `np.mean(arr, axis=0)` is far faster than looping over rows and calling `np.mean(row)`.

2. **Use `np.nan*` functions for real-world data.** Missing values are common; `np.nanmean`, `np.nanstd`, `np.nanpercentile` handle them gracefully.

3. **Pre-allocate results for rolling statistics.** Avoid `np.append` in loops when computing rolling measures.

4. **Choose `ddof` deliberately.** Understand whether you're computing population or sample statistics.

5. **Use `out` parameter for repeated computations:**

```python
# Reuse array memory
result = np.empty(1000)
for i in range(100):
    np.cumsum(data[i], out=result)  # no re-allocation
```

6. **Batch percentile computations.** Compute multiple percentiles in one call:

```python
# FAST — one pass through data
vals = np.percentile(data, [5, 25, 50, 75, 95])

# SLOW — five separate passes
val1 = np.percentile(data, 5)
val2 = np.percentile(data, 25)
# ...
```

---

## Review Questions

1. What is the difference between `np.var(arr, ddof=0)` and `np.var(arr, ddof=1)`? When would you use each?
2. How do you compute the mode when NumPy doesn't provide a `np.mode` function?
3. Why is the median more robust to outliers than the mean? Provide a concrete example.
4. What does the correlation coefficient measure and what are its bounds?
5. Explain the relationship between covariance and correlation. How do you convert one to the other?
6. What do positive and negative skewness indicate about a distribution?
7. How does a moving average help in time series analysis? What is the tradeoff with window size?

---

## Summary

In this module, you learned:

- **Central tendency**: `np.mean`, `np.median`, and mode (via `np.unique` + `argmax`)
- **Spread**: `np.var` and `np.std` with population vs sample (`ddof`) distinction
- **Position**: `np.percentile` and `np.quantile` for distribution analysis
- **Extremes**: `np.min`, `np.max`, `np.ptp`, `np.argmin`, `np.argmax`
- **Relationships**: `np.cov` for covariance matrices, `np.corrcoef` for standardized correlation
- **Distribution shape**: Skewness (asymmetry) and kurtosis (tailedness)
- **Smoothing**: Moving averages (SMA, EMA) for trend extraction
- **Real-world application**: Climate and rainfall analysis with synthetic data

In the next module, we'll explore NumPy's linear algebra capabilities — from basic matrix operations to eigenvalue decomposition and SVD.

---

## Practice Exercises

**Exercise 1:** Generate a synthetic dataset of 365 daily temperatures with a sinusoidal seasonal pattern, mean of 20°C, and standard deviation of 8°C. Compute the mean, median, variance, and standard deviation for each month (assuming 30.4 days/month).

**Exercise 2:** Create a 1000×5 array of random data. Compute the correlation matrix and identify which pair of columns has the strongest correlation. Verify this by computing the covariance between those columns.

**Exercise 3:** Implement a function `detect_outliers(arr, method='iqr')` that identifies outliers using either the IQR method ($1.5 \times \text{IQR}$) or the standard deviation method ($3\sigma$). Return both the boolean mask and the count of outliers.

**Exercise 4:** Generate two correlated time series (correlation coefficient ~0.7). Verify the correlation using `np.corrcoef`. Add noise to reduce the correlation to ~0.3.

**Exercise 5:** Compute a 7-day moving average and moving standard deviation for a year of daily temperature data. Identify periods where the temperature deviates more than 2 standard deviations from the moving average — these are "anomalous" periods.

**Exercise 6:** Generate data with positive skew (e.g., exponential distribution) and negative skew (e.g., reflected exponential). Verify the skewness using your implementation from this module and confirm that the mean > median for positive skew.
