# Module 1: Introduction to NumPy — Exercises

## Exercise 1: Your First Array
Create a 1-dimensional NumPy array from the list `[10, 20, 30, 40, 50]` and print it.

```{admonition} Tip
:class: tip
Use `np.array()` to convert a Python list into a NumPy array.
```

**Expected output:**
```
[10 20 30 40 50]
```

## Exercise 2: Array Properties
Create an array of shape `(4, 5)` filled with zeros. Print its `ndim`, `shape`, `size`, and `dtype` attributes.

```{admonition} Tip
:class: tip
Use `np.zeros((4, 5))` and then access `.ndim`, `.shape`, `.size`, `.dtype`.
```

**Expected output:**
```
ndim: 2
shape: (4, 5)
size: 20
dtype: float64
```

## Exercise 3: Basic Arithmetic
Given `a = np.array([1, 2, 3, 4])` and `b = np.array([5, 6, 7, 8])`, compute element-wise addition, subtraction, multiplication, and division.

```{admonition} Tip
:class: tip
NumPy operators work element-wise by default.
```

**Expected output:**
```
Add:  [ 6  8 10 12]
Sub:  [-4 -4 -4 -4]
Mul:  [ 5 12 21 32]
Div:  [0.2 0.33333333 0.42857143 0.5]
```

## Exercise 4: Array of Ones with Custom dtype
Create a 1-D array of 10 ones with `dtype=int32`.

```{admonition} Tip
:class: tip
Use `np.ones(10, dtype=np.int32)`.
```

**Expected output:**
```
[1 1 1 1 1 1 1 1 1 1]
dtype: int32
```

## Exercise 5: arange and Reshape
Use `np.arange` to create numbers 0 to 11, then reshape into a `3x4` matrix.

```{admonition} Tip
:class: tip
`np.arange(12).reshape(3, 4)` does this in one step.
```

**Expected output:**
```
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
```

## Exercise 6: linspace
Create 7 equally spaced numbers between 0 and 1 (inclusive).

```{admonition} Tip
:class: tip
Use `np.linspace(0, 1, 7)`.
```

**Expected output:**
```
[0.         0.16666667 0.33333333 0.5        0.66666667 0.83333333 1.        ]
```

## Exercise 7: Sum and Mean
Given `arr = np.array([[2, 4], [6, 8]])`, compute the sum of all elements and the mean.

```{admonition} Tip
:class: tip
Use `arr.sum()` and `arr.mean()`.
```

**Expected output:**
```
Sum:  20
Mean: 5.0
```

## Exercise 8: Universal Functions
Apply `np.sqrt`, `np.square`, and `np.exp` to `arr = np.array([1, 4, 9, 16])`.

```{admonition} Tip
:class: tip
NumPy universal functions operate element-wise.
```

**Expected output:**
```
sqrt: [1. 2. 3. 4.]
square: [  1  16  81 256]
exp: [2.71828183e+00 5.45981500e+01 8.10308393e+03 8.88611052e+06]
```

## Exercise 9: Mini Project — Simple Calculator
Write a NumPy-based calculator that takes two arrays `a = np.array([10, 20, 30])` and `b = np.array([3, 4, 5])` and prints `a + b`, `a - b`, `a * b`, `a / b`, `a ** b`, and `a % b`.

```{admonition} Tip
:class: tip
Each operation is a single line — use the corresponding operator or `np.add`, `np.subtract`, etc.
```

**Expected output:**
```
a + b = [13 24 35]
a - b = [ 7 16 25]
a * b = [ 30  80 150]
a / b = [3.33333333 5.         6.        ]
a ** b = [1000 160000 24300000]
a % b = [1 0 0]
```

## Exercise 10: Challenge — Temperature Analysis
Convert temperatures from Celsius to Fahrenheit for `celsius = np.array([0, 10, 20, 30, 40, 100])` using the formula `F = C * 9/5 + 32`. Then find the min, max, and average Fahrenheit temperature.

```{admonition} Tip
:class: tip
The formula works element-wise. Chain `.min()`, `.max()`, and `.mean()` on the result.
```

**Expected output:**
```
Fahrenheit: [ 32.  50.  68.  86. 104. 212.]
Min: 32.0  Max: 212.0  Avg: 92.0
```
