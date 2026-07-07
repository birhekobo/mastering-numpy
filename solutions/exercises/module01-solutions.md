# Module 1: Introduction to NumPy — Solutions

## Exercise 1: Your First Array
```python
import numpy as np
arr = np.array([10, 20, 30, 40, 50])
print(arr)
```
**Output:** `[10 20 30 40 50]`
**Approach:** `np.array()` converts a Python list to a NumPy array.

## Exercise 2: Array Properties
```python
arr = np.zeros((4, 5))
print("ndim:", arr.ndim)
print("shape:", arr.shape)
print("size:", arr.size)
print("dtype:", arr.dtype)
```
**Output:** `ndim: 2, shape: (4, 5), size: 20, dtype: float64`

## Exercise 3: Basic Arithmetic
```python
a = np.array([1, 2, 3, 4])
b = np.array([5, 6, 7, 8])
print("Add:", a + b)
print("Sub:", a - b)
print("Mul:", a * b)
print("Div:", a / b)
```

## Exercise 4: Array of Ones with Custom dtype
```python
arr = np.ones(10, dtype=np.int32)
print(arr)
print("dtype:", arr.dtype)
```

## Exercise 5: arange and Reshape
```python
arr = np.arange(12).reshape(3, 4)
print(arr)
```

## Exercise 6: linspace
```python
arr = np.linspace(0, 1, 7)
print(arr)
```

## Exercise 7: Sum and Mean
```python
arr = np.array([[2, 4], [6, 8]])
print("Sum:", arr.sum())
print("Mean:", arr.mean())
```

## Exercise 8: Universal Functions
```python
arr = np.array([1, 4, 9, 16])
print("sqrt:", np.sqrt(arr))
print("square:", np.square(arr))
print("exp:", np.exp(arr))
```

## Exercise 9: Mini Project — Simple Calculator
```python
a = np.array([10, 20, 30])
b = np.array([3, 4, 5])
print("a + b =", a + b)
print("a - b =", a - b)
print("a * b =", a * b)
print("a / b =", a / b)
print("a ** b =", a ** b)
print("a % b =", a % b)
```

## Exercise 10: Challenge — Temperature Analysis
```python
celsius = np.array([0, 10, 20, 30, 40, 100])
fahrenheit = celsius * 9/5 + 32
print("Fahrenheit:", fahrenheit)
print("Min:", fahrenheit.min(), "Max:", fahrenheit.max(), "Avg:", fahrenheit.mean())
```
