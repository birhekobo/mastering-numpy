# Module 3: Array Creation Techniques — Solutions

## Exercise 1: zeros_like and ones_like
```python
arr = np.array([[1, 2], [3, 4]])
print("zeros_like:\n", np.zeros_like(arr))
print("ones_like:\n", np.ones_like(arr))
```

## Exercise 2: empty and full
```python
print("empty (values may vary):\n", np.empty((3, 3)))
print("full:\n", np.full((3, 3), 7))
```

## Exercise 3: eye and identity
```python
print("eye:\n", np.eye(5)[:3, :3])
print("identity (same):\n", np.identity(5)[:3, :3])
```

## Exercise 4: diag
```python
d = np.array([1, 2, 3, 4])
mat = np.diag(d)
print("Diagonal matrix:\n", mat)
print("Extracted diagonal:", np.diag(mat))
```

## Exercise 5: Random Integers
```python
np.random.seed(42)
arr = np.random.randint(10, 51, size=(4, 4))
print(arr)
```

## Exercise 6: Random Normal Distribution
```python
samples = np.random.randn(1000)
print(f"Mean: {samples.mean():.3f}")
print(f"Std:  {samples.std():.3f}")
```

## Exercise 7: Random Seed
```python
np.random.seed(42); a = np.random.rand(5)
np.random.seed(42); b = np.random.rand(5)
print("Match:", np.allclose(a, b))
```

## Exercise 8: Structured Array with Multiple dtypes
```python
dtype = np.dtype([('id', 'i4'), ('score', 'f8'), ('grade', 'U1')])
data = np.array([(1, 85.5, 'B'), (2, 92.3, 'A'), (3, 78.0, 'C'), (4, 95.1, 'A'), (5, 67.8, 'D')], dtype=dtype)
print(data)
print("Scores:", data['score'])
```

## Exercise 9: fromfunction
```python
arr = np.fromfunction(lambda i, j: i * j, (5, 5), dtype=int)
print(arr)
```

## Exercise 10: meshgrid
```python
x = np.array([0, 1, 2]); y = np.array([10, 20])
X, Y = np.meshgrid(x, y)
print("X:\n", X); print("Y:\n", Y)
```

## Exercise 11: Challenge — Multiplication Table
```python
table = np.fromfunction(lambda i, j: (i+1) * (j+1), (10, 10), dtype=int)
print(table)
```
