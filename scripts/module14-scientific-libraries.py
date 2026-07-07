"""
Module 14: Working with Scientific Libraries
Integration with Pandas, SciPy, xarray, scikit-learn
"""
import numpy as np

print("="*60)
print("MODULE 14: SCIENTIFIC LIBRARIES INTEGRATION")
print("="*60)

rng = np.random.default_rng(42)

# 1. Pandas Integration (if available)
print("\n--- Pandas Integration ---")
try:
    import pandas as pd
    n_samples = 1000
    data = np.column_stack([
        rng.normal(0, 1, n_samples),
        rng.normal(15, 5, n_samples),
        rng.uniform(0, 360, n_samples),
        rng.exponential(5, n_samples),
    ])
    df = pd.DataFrame(data, columns=['temp', 'precip', 'wind_dir', 'wind_speed'])
    df['station'] = rng.choice(['A', 'B', 'C', 'D'], n_samples)
    print("DataFrame head:\n", df.head())
    print(f"Shape: {df.shape}")

    # Vectorized ops between NumPy and Pandas
    temp_np = df['temp'].values
    print(f"Temp array type: {type(temp_np)}")
    df['temp_fahrenheit'] = df['temp'] * 9/5 + 32
    print("Temp + Fahrenheit:\n", df[['temp', 'temp_fahrenheit']].head())

    # Groupby
    station_stats = df.groupby('station')['temp'].agg(['mean', 'std']).round(2)
    print("Station stats:\n", station_stats)
except ImportError:
    print("Pandas not installed. Skipping Pandas examples.")

# 2. SciPy Integration (if available)
print("\n--- SciPy Integration ---")
try:
    from scipy import ndimage, signal, stats, optimize, integrate

    # ndimage
    image = np.zeros((200, 200))
    for cx, cy in [(50, 50), (120, 80), (80, 150), (150, 130)]:
        y, x = np.ogrid[:200, :200]
        image += np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 15**2))
    image += rng.normal(0, 0.05, image.shape)

    smoothed = ndimage.gaussian_filter(image, sigma=3)
    edges_x = ndimage.sobel(image, axis=0)
    edges_y = ndimage.sobel(image, axis=1)
    edges_magnitude = np.hypot(edges_x, edges_y)
    print(f"Original mean: {image.mean():.4f}")
    print(f"Smoothed mean: {smoothed.mean():.4f}")
    print(f"Edge max: {edges_magnitude.max():.4f}")

    # signal
    t = np.linspace(0, 10, 1000)
    signal_clean = np.sin(2 * np.pi * 2 * t) + 0.5 * np.sin(2 * np.pi * 10 * t)
    signal_noisy = signal_clean + rng.normal(0, 0.3, len(t))
    sos = signal.butter(4, 8, 'low', fs=100, output='sos')
    signal_filtered = signal.sosfilt(sos, signal_noisy)
    print(f"Signal RMS noise: {np.std(signal_noisy - signal_clean):.4f}")
    print(f"Signal RMS filtered: {np.std(signal_filtered - signal_clean):.4f}")

    # stats
    data_normal = rng.normal(5, 2, 1000)
    data_skewed = rng.exponential(2, 1000)
    t_stat, p_ttest = stats.ttest_ind(data_normal, data_skewed)
    print(f"t-test: t={t_stat:.4f}, p={p_ttest:.4f}")

    # optimize
    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
    result = optimize.minimize(rosenbrock, x0=[0, 0], method='L-BFGS-B')
    print(f"Optimization: x={result.x.round(4)}, f(x)={result.fun:.6f}")

    # integrate
    def integrand(x):
        return np.sin(x) * np.exp(-x/5)
    result_i, error = integrate.quad(integrand, 0, 10)
    print(f"Integral: {result_i:.6f} +/- {error:.2e}")

except ImportError:
    print("SciPy not installed. Skipping SciPy examples.")

# 3. xarray Integration (if available)
print("\n--- xarray Integration ---")
try:
    import xarray as xr
    import pandas as pd

    times = pd.date_range('2020-01-01', periods=365, freq='D')
    lats = np.linspace(-90, 90, 50)
    lons = np.linspace(-180, 180, 100)

    temp_data = 15 - 20 * np.abs(lats[:, np.newaxis]) / 90
    temp_data = (temp_data[:, np.newaxis, :]
                 + 10 * np.sin(2 * np.pi * times.dayofyear.values / 365)[np.newaxis, :, np.newaxis])
    temp_data += rng.normal(0, 1, (50, 365, 100))

    da_temp = xr.DataArray(temp_data, dims=['latitude', 'time', 'longitude'],
                           coords={'latitude': lats, 'longitude': lons, 'time': times},
                           name='temperature')
    print(f"DataArray shape: {da_temp.shape}")
    global_mean = da_temp.mean(dim=['latitude', 'longitude'])
    print(f"Global mean temp: {global_mean.mean().values:.2f} C")

    temp_numpy = da_temp.values
    print(f"NumPy array shape: {temp_numpy.shape}")

except ImportError:
    print("xarray not installed. Skipping xarray examples.")

# 4. scikit-learn Integration (if available)
print("\n--- scikit-learn Integration ---")
try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score

    X_sk = np.column_stack([
        rng.normal(0, 1, 2000), rng.normal(5, 2, 2000),
        rng.uniform(0, 10, 2000), rng.choice([0, 1, 2], 2000),
    ])
    y_sk = 3 * X_sk[:, 0] + 0.5 * X_sk[:, 1] - 2 * X_sk[:, 2] + rng.normal(0, 1, 2000)

    X_train, X_test, y_train, y_test = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"LinearRegression: MSE={mse:.4f}, R2={r2:.4f}")

except ImportError:
    print("scikit-learn not installed. Skipping sklearn examples.")

# 5. Interoperability pattern: NumPy -> SciPy
print("\n--- Interoperability Patterns ---")

# Pattern: NumPy signal generation -> SciPy filtering
t = np.linspace(0, 1, 1000)
np_signal = np.sin(2 * np.pi * 5 * t) + 0.3 * np.sin(2 * np.pi * 50 * t)
print(f"Signal: len={len(np_signal)}, mean={np_signal.mean():.4f}")

try:
    from scipy import signal
    sos = signal.butter(4, 30, 'low', fs=1000, output='sos')
    np_filtered = signal.sosfilt(sos, np_signal)
    print(f"Filtered: mean={np_filtered.mean():.4f}")
except ImportError:
    pass

print("\nModule 14 complete!")
