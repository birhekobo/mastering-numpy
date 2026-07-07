#import "../macros.typ": code-block

== Descriptive Statistics
```python
np.mean(arr)          # arithmetic mean
np.median(arr)        # median
np.std(arr)           # standard deviation
np.var(arr)           # variance
np.percentile(arr, q) # percentiles
```

== Correlation and Covariance
```python
np.corrcoef(x, y)     # correlation coefficient matrix
np.cov(x, y)          # covariance matrix
```

== Moving Averages
Using convolution:
```python
np.convolve(prices, np.ones(3)/3, mode='valid')
```

== Outlier Detection — IQR Method
```python
Q1, Q3 = np.percentile(arr, [25, 75])
IQR = Q3 - Q1
outliers = arr[(arr < Q1 - 1.5*IQR) | (arr > Q3 + 1.5*IQR)]
```

== Z-Score Method
```python
z = np.abs((arr - arr.mean()) / arr.std())
outliers = arr[z > 2]
```

== Running/Cumulative Statistics
```python
running_mean = np.cumsum(arr) / np.arange(1, len(arr)+1)
running_max = np.maximum.accumulate(arr)
```

== Missing Data Handling
```python
np.nanmean(arr)     # mean ignoring NaN
np.nanstd(arr)      # std ignoring NaN
np.isnan(arr)       # boolean mask of NaN
```
