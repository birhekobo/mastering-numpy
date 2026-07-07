# Module 6: Statistical Analysis with NumPy — Solutions

## Exercise 1: Basic Statistics
```python
arr = np.array([23, 45, 67, 12, 89, 34, 56, 78, 90, 11])
print(f"Mean:  {np.mean(arr):.2f}")
print(f"Median: {np.median(arr):.2f}")
print(f"Std:   {np.std(arr):.2f}")
print(f"Var:   {np.var(arr):.2f}")
```

## Exercise 2: Percentiles and Quartiles
```python
p = np.percentile(arr, [25, 50, 75])
print(f"25%: {p[0]:.2f}   50%: {p[1]:.2f}   75%: {p[2]:.2f}")
```

## Exercise 3: Correlation Matrix
```python
data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
print(np.corrcoef(data))
```

## Exercise 4: Covariance Matrix
```python
np.random.seed(42)
x = np.random.rand(100)
y = 2*x + np.random.normal(0, 0.1, 100)
print("Covariance matrix:\n", np.cov(x, y))
```

## Exercise 5: Moving Average (SMA)
```python
prices = np.array([10, 12, 11, 14, 13, 15, 16, 14, 17, 18])
sma = np.convolve(prices, np.ones(3)/3, mode='valid')
print("SMA(3):", np.round(sma, 2))
```

## Exercise 6: Outlier Detection — IQR Method
```python
arr = np.array([10, 12, 13, 15, 16, 18, 20, 22, 25, 30, 100, 110])
Q1, Q3 = np.percentile(arr, [25, 75])
IQR = Q3 - Q1
outliers = arr[(arr < Q1 - 1.5*IQR) | (arr > Q3 + 1.5*IQR)]
print(f"Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
print("Outliers:", outliers)
```

## Exercise 7: Z-Score Outlier Detection
```python
z = np.abs((arr - arr.mean()) / arr.std())
print("Z-scores > 2:", arr[z > 2])
```

## Exercise 8: Descriptive Statistics by Category
```python
cats = np.array(['A', 'A', 'B', 'B', 'C', 'C'])
vals = np.array([10, 20, 15, 25, 30, 35])
for cat in np.unique(cats):
    print(f"{cat}: {vals[cats == cat].mean()}")
```

## Exercise 9: Running Statistics
```python
np.random.seed(42)
arr = np.random.randn(1000)
running_mean = np.cumsum(arr) / np.arange(1, 1001)
print("Running mean (first 10):", np.round(running_mean[:10], 2))
```

## Exercise 10: Challenge — Portfolio Risk
```python
np.random.seed(42)
returns = np.random.randn(252, 3) * 0.02
cov = np.cov(returns.T)
w = np.array([1/3, 1/3, 1/3])
var = w @ cov @ w
print("Portfolio variance:", f"{var:.5f}")
print("Portfolio risk (std):", f"{np.sqrt(var):.4f}")
```
