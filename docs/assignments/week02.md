# Week 02 Assignment: Indexing, Math Operations, and Statistics

**Covers Modules 4–6** | Due: [Insert Date]

---

```{admonition} Note
:class: note
Complete all problems using NumPy. Avoid Python loops where possible — use vectorized operations.
```

## Problems

### Problem 1 — Basic Indexing (Theory)
Given `arr = np.array([10, 20, 30, 40, 50])`, write expressions to:
1. Access the third element
2. Access elements from index 1 to 4 (exclusive)
3. Access every other element starting from index 0
4. Access the last element using a negative index

### Problem 2 — 2D Slicing
```python
arr = np.array([[1,  2,  3,  4],
                [5,  6,  7,  8],
                [9, 10, 11, 12]])
```
Use slicing to extract:
1. The first row
2. The last two columns
3. A 2x2 sub-array from the top-left corner
4. The entire array in reverse row order

### Problem 3 — Boolean & Fancy Indexing
```python
arr = np.array([12, 25, 8, 42, 17, 30, 5])
```
1. Use boolean indexing to select elements greater than 15
2. Use fancy indexing to select elements at positions `[0, 3, 5]`
3. Replace all elements less than 10 with `0`

### Problem 4 — Broadcasting
Perform the following operations without explicit loops:
1. Add `[10, 20, 30]` to each row of a 4x3 array
2. Multiply a 3x1 column vector by a 1x4 row vector

```{admonition} Warning
:class: warning
Make sure array shapes are compatible for broadcasting.
```

### Problem 5 — Universal Functions
```python
arr = np.array([1, 2, 3, 4, 5])
```
Compute:
1. `np.sqrt(arr)`
2. `np.exp(arr)`
3. `np.sin(arr)` — compare with Python's `math.sin` performance (just note the difference)

### Problem 6 — Descriptive Statistics
```python
data = np.array([23, 45, 56, 12, 78, 34, 91, 45, 67, 29])
```
Compute:
1. Mean, median, and standard deviation
2. Minimum and maximum values
3. 25th, 50th, and 75th percentiles
4. The indices of the 3 largest values (use `np.argsort`)

### Problem 7 — Axis-wise Statistics
```python
matrix = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
```
Compute the mean along:
1. Axis 0 (column-wise)
2. Axis 1 (row-wise)
3. The entire flattened array

Explain what happens in each case.

---

## Mini-Project — Weather Data Analysis (Extra Credit)

Given the weekly temperature data (4 weeks × 7 days), compute:
```python
temps = np.array([
    [22, 24, 19, 21, 25, 26, 23],  # Week 1
    [20, 18, 22, 24, 27, 29, 28],  # Week 2
    [30, 32, 31, 29, 28, 27, 26],  # Week 3
    [15, 17, 16, 19, 21, 20, 18],  # Week 4
])
```

1. Find the hottest and coldest day across all 4 weeks
2. Find the week with the highest average temperature
3. Find all days where temperature exceeded 25°C
4. Compute the day-by-day average across all 4 weeks

---

## Submission Guidelines

- Submit as `.py` or `.ipynb`
- Include printed output for each result
- Use comments to explain indexing logic
- Name format: `Week02_YourName.ext`

## Grading Rubric

| Criteria | Points |
|---|---|
| Problems 1–3 (Indexing) | 30 pts |
| Problem 4 (Broadcasting) | 10 pts |
| Problem 5 (Universal Functions) | 10 pts |
| Problems 6–7 (Statistics) | 25 pts |
| Mini-Project | 15 pts |
| Code quality & vectorization | 10 pts |
| **Total** | **100 pts** |
```
