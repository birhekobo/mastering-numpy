# Quiz 06: Statistics — Answer Key

**1. Which function computes the arithmetic mean?**
**Answer: A) `np.mean()`**
`np.mean()` computes the arithmetic mean along the specified axis.

**2. True or False: `np.std()` computes the variance.**
**Answer: False**
`np.std()` computes standard deviation; `np.var()` computes variance.

**3. Fill in the blank: `result = np.___(arr)  # returns 3.0`**
**Answer: median**
`np.median([1, 2, 3, 4, 5])` returns 3.0, the middle value.

**4. What does `np.percentile(arr, 25)` return?**
**Answer: B) The value below which 25% of the data falls**
The 25th percentile is the first quartile.

**5. True or False: The `axis` parameter specifies the dimension for the operation.**
**Answer: True**
`axis=0` operates column-wise; `axis=1` row-wise.

**6. Fill in the blank: `result = arr.___(axis=0)  # returns [1, 2]`**
**Answer: min**
`arr.min(axis=0)` finds the minimum along each column.

**7. Which function computes the product of all array elements?**
**Answer: A) `np.prod()`**
`np.prod()` returns the product of all elements.

**8. True or False: `np.nanmean()` ignores NaN values.**
**Answer: True**
`np.nanmean()` computes the mean while excluding NaN entries.

**9. Fill in the blank: `result = np.___(arr)  # correlation matrix`**
**Answer: corrcoef**
`np.corrcoef(arr)` returns the correlation coefficient matrix.

**10. What does `np.var()` compute?**
**Answer: B) Variance**
`np.var()` computes the variance (mean of squared deviations from the mean).
