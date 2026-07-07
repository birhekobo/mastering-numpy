# Week 05 Assignment: Visualization, Scientific Libraries, and Capstone

**Covers Modules 13–15** | Due: [Insert Date]

---

```{admonition} Warning
:class: warning
This is the final assignment. It integrates everything from the course. Install required libraries: `pip install numpy scipy matplotlib pandas scikit-learn`
```

## Problems

### Problem 1 — Basic Plotting
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2*np.pi, 2*np.pi, 500)
```
Create a 2×1 subplot figure:
1. Top: plot `sin(x)` and `cos(x)` on the same axes with different colors and a legend
2. Bottom: plot `sin(x) * cos(x)` with a dashed red line

Add axis labels, a title, and a grid to each subplot.

### Problem 2 — Histogram & Statistical Visualization
```python
data = np.random.normal(170, 10, 1000)  # heights in cm
```
1. Create a histogram with 30 bins, density=True
2. Overlay the theoretical normal distribution curve using `scipy.stats.norm.pdf`
3. Add vertical lines for the mean and ±1 standard deviation

### Problem 3 — Image Processing
```python
from scipy import ndimage
import matplotlib.pyplot as plt

image = np.random.rand(100, 100)
```
1. Apply a Gaussian filter with sigma=2 using `ndimage.gaussian_filter`
2. Compute the gradient magnitude using `ndimage.sobel` (edge detection)
3. Display the original, filtered, and edge-detected images side by side using `plt.subplots` and `plt.imshow`

### Problem 4 — Data Analysis with pandas + NumPy
```python
import pandas as pd

# Create a DataFrame
dates = pd.date_range('2024-01-01', periods=100)
df = pd.DataFrame({
    'date': dates,
    'value': np.random.randn(100).cumsum() + 100
})
```
1. Convert the 'value' column to a NumPy array and compute its rolling mean (use `np.convolve` with a window of 7)
2. Add the rolling mean as a new column to the DataFrame
3. Plot both the original values and the rolling mean

### Problem 5 — Data Cleaning Pipeline
```python
data = np.array([1, 2, np.nan, 4, np.nan, 6, 7, 8, np.nan, 10])
```
1. Identify NaN positions using `np.isnan`
2. Replace NaN values with the mean of the valid entries
3. Return the cleaned array

### Problem 6 — End-to-End Workflow
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X, y = iris.data, iris.target
```
1. Split into 70% train, 30% test
2. Standardize features using `StandardScaler` (fit on train, transform both)
3. Compute the covariance matrix of the standardized training data
4. Compute eigenvalues and eigenvectors of the covariance matrix
5. Project the data onto the first 2 principal components using the eigenvectors
6. Explain what information is preserved by the first 2 components

### Problem 7 — Custom NumPy Function
Write a function `normalize(X, axis=0)` that:
1. Subtracts the mean along the given axis
2. Divides by the standard deviation along the given axis
3. Handles the case where standard deviation is zero (return 0 for those entries)
4. Does NOT use `sklearn.preprocessing.StandardScaler`

---

## Mini-Project — Complete Data Analysis Pipeline (Extra Credit)

Analyze the Wine Quality dataset (red wine) from `sklearn.datasets` (or load from URL):

1. **Load & explore**: shape, feature names, summary statistics
2. **Clean**: check for missing values, handle any found
3. **Visualize**: create a correlation matrix heatmap using `plt.imshow` or `plt.matshow`
4. **Model**: implement a binary classifier using logistic regression via the normal equation:
   - Convert quality scores to binary (≥7 = good, else not good)
   - Split into train/test
   - Standardize features
   - Train using the normal equation (from Week 04)
   - Evaluate accuracy on test set
5. **Report**: print a summary of findings including accuracy and key correlations

```{admonition} Tip
:class: tip
Use `np.where(quality >= 7, 1, 0)` to create binary labels. Use `np.linalg.solve` for the normal equation.
```

---

## Submission Guidelines

- Submit as a single `.ipynb` notebook
- Include all code, outputs, and plots inline
- Use Markdown cells to explain your approach for each problem
- Name format: `Week05_YourName.ipynb`

## Grading Rubric

| Criteria | Points |
|---|---|
| Problems 1–2 (Visualization) | 20 pts |
| Problem 3 (Image Processing) | 10 pts |
| Problems 4–5 (Data Analysis) | 15 pts |
| Problems 6–7 (ML Workflow) | 25 pts |
| Mini-Project | 20 pts |
| Code quality & documentation | 10 pts |
| **Total** | **100 pts** |
```
