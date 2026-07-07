"""
Module 6: Statistics with NumPy
Statistics: mean, median, variance, std, percentiles, correlation, covariance, climate data
"""
import numpy as np

print("="*60)
print("MODULE 6: STATISTICS WITH NUMPY")
print("="*60)

rng = np.random.default_rng(42)

# Generate synthetic climate data
n_years, n_months, n_days = 5, 12, 30
temps = rng.normal(loc=15, scale=10, size=(n_years, n_months, n_days))
seasonal_offset = np.arange(1, 13)
seasonal_effect = 12 * np.sin((seasonal_offset - 1) * 2 * np.pi / 12)
temps += seasonal_effect[np.newaxis, :, np.newaxis]

print(f"Temperature array shape: {temps.shape}")
print(f"Mean temperature: {np.mean(temps):.2f}C")

# 1. Central tendency
print("\n--- Central Tendency ---")
print(f"Global mean: {np.mean(temps):.2f}C")
print(f"Global median: {np.median(temps):.2f}C")
print(f"Mean - Median diff: {np.mean(temps) - np.median(temps):.2f}")

mean_per_month = np.mean(temps, axis=(0, 2))
print(f"Mean per month: {mean_per_month.round(2)}")

mean_per_year = np.mean(temps, axis=(1, 2))
print(f"Mean per year: {mean_per_year.round(2)}")

# 2. Mode via unique
print("\n--- Mode ---")
temp_rounded = np.round(temps.flatten())
unique_vals, counts = np.unique(temp_rounded, return_counts=True)
modes = unique_vals[counts == counts.max()]
print(f"Most common temp: {modes}, freq: {counts.max()}")

# 3. Variance and standard deviation
print("\n--- Variance and Std ---")
print(f"Pop variance: {np.var(temps):.4f}")
print(f"Sample variance: {np.var(temps, ddof=1):.4f}")
print(f"Global std: {np.std(temps):.2f}C")

# 68-95-99.7 rule
mean = np.mean(temps); std = np.std(temps)
within_1s = np.mean(np.abs(temps - mean) <= std)
within_2s = np.mean(np.abs(temps - mean) <= 2 * std)
within_3s = np.mean(np.abs(temps - mean) <= 3 * std)
print(f"Within 1s: {within_1s:.1%}, 2s: {within_2s:.1%}, 3s: {within_3s:.1%}")

# 4. Percentiles
print("\n--- Percentiles ---")
percentiles = [0, 25, 50, 75, 100]
p_vals = np.percentile(temps, percentiles)
for p, v in zip(percentiles, p_vals):
    print(f"  {p:3d}th: {v:.2f}C")
q75, q25 = np.percentile(temps, [75, 25])
print(f"IQR: {q75 - q25:.2f}C")

# 5. Min, max, range
print("\n--- Min/Max ---")
t_min, t_max = np.min(temps), np.max(temps)
print(f"Min: {t_min:.2f}, Max: {t_max:.2f}, Range: {t_max - t_min:.2f}")

flat_idx_min = np.argmin(temps)
flat_idx_max = np.argmax(temps)
min_loc = np.unravel_index(flat_idx_min, temps.shape)
max_loc = np.unravel_index(flat_idx_max, temps.shape)
print(f"Coldest: year={min_loc[0]}, month={min_loc[1]}, day={min_loc[2]}")
print(f"Hottest: year={max_loc[0]}, month={max_loc[1]}, day={max_loc[2]}")

# 6. Correlation and covariance
print("\n--- Correlation and Covariance ---")
precip = rng.exponential(scale=5, size=temps.shape)
temps_flat = temps.reshape(-1)
precip_flat = precip.reshape(-1)

cov_matrix = np.cov(temps_flat, precip_flat)
print("Covariance matrix:")
print(f"            Temp     Precip")
print(f"Temp    {cov_matrix[0,0]:8.2f}  {cov_matrix[0,1]:8.2f}")
print(f"Precip  {cov_matrix[1,0]:8.2f}  {cov_matrix[1,1]:8.2f}")

corr_matrix = np.corrcoef(temps_flat, precip_flat)
print(f"Correlation coefficient: {corr_matrix[0,1]:.4f}")

# 7. Skewness and kurtosis
print("\n--- Skewness and Kurtosis ---")

def skewness(arr):
    n = arr.size
    m = np.mean(arr)
    m2 = np.sum((arr - m) ** 2) / n
    m3 = np.sum((arr - m) ** 3) / n
    g1 = m3 / (m2 ** 1.5)
    g1 *= np.sqrt(n * (n - 1)) / (n - 2)
    return g1

def kurtosis(arr, excess=True):
    n = arr.size
    m = np.mean(arr)
    m2 = np.sum((arr - m) ** 2) / n
    m4 = np.sum((arr - m) ** 4) / n
    k = m4 / (m2 ** 2)
    return k - 3 if excess else k

skew = skewness(temps)
kurt = kurtosis(temps)
print(f"Skewness: {skew:.4f}")
print(f"Excess kurtosis: {kurt:.4f}")

# 8. Moving averages
print("\n--- Moving Averages ---")
year1_temps = temps[0, :, :].flatten()

def moving_average(arr, window_size):
    kernel = np.ones(window_size) / window_size
    return np.convolve(arr, kernel, mode='valid')

window = 30
sma = moving_average(year1_temps, window)
pad_before = window - 1
sma_padded = np.concatenate([np.full(pad_before, np.nan), sma])
print(f"Original: {year1_temps.shape}, Smoothed: {sma_padded.shape}")
print(f"First 5 original: {year1_temps[:5]}")
print(f"First 5 smoothed: {sma_padded[:5]}")

# 9. Climate data analysis
print("\n--- Climate Data Analysis ---")

def analyze_climate_data(temps, precip=None):
    results = {}
    results['mean'] = np.mean(temps)
    results['median'] = np.median(temps)
    results['std'] = np.std(temps)
    results['min'] = np.min(temps)
    results['max'] = np.max(temps)
    results['percentiles'] = {
        'q1': np.percentile(temps, 25),
        'q3': np.percentile(temps, 75),
        'iqr': np.percentile(temps, 75) - np.percentile(temps, 25),
    }
    results['monthly_mean'] = np.mean(temps, axis=(0, 2))
    results['monthly_std'] = np.std(temps, axis=(0, 2))
    yearly_means = np.mean(temps, axis=(1, 2))
    results['warming_rate'] = np.polyfit(np.arange(len(yearly_means)), yearly_means, 1)[0]
    if precip is not None:
        results['temp_precip_corr'] = np.corrcoef(temps.reshape(-1), precip.reshape(-1))[0, 1]
    results['cold_days_pct'] = np.mean(temps < np.percentile(temps, 5)) * 100
    results['hot_days_pct'] = np.mean(temps > np.percentile(temps, 95)) * 100
    return results

climate_stats = analyze_climate_data(temps, precip)
for key, value in climate_stats.items():
    if isinstance(value, dict):
        print(f"{key}:")
        for k, v in value.items():
            print(f"  {k}: {v:.2f}")
    elif isinstance(value, np.ndarray):
        print(f"{key}: {value}")
    else:
        print(f"{key}: {value:.4f}")

print("\nModule 6 complete!")
