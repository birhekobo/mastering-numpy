# Module 5: Universal Functions and Broadcasting — Solutions

## Exercise 1: Element-wise Ufuncs
```python
arr = np.array([0, np.pi/4, np.pi/2, np.pi])
print("sin:", np.sin(arr))
print("cos:", np.cos(arr))
print("tan:", np.tan(arr))
```

## Exercise 2: add.reduce
```python
arr = np.arange(1, 101)
print("Sum 1 to 100:", np.add.reduce(arr))
```

## Exercise 3: accumulate
```python
print("Factorials 1-10:", np.multiply.accumulate(np.arange(1, 11)))
```

## Exercise 4: Basic Broadcasting
```python
matrix = np.ones((4, 3))
row = np.array([1, 2, 3])
print(matrix + row)
```

## Exercise 5: Broadcasting with Column Vector
```python
matrix = np.ones((4, 3))
col = np.array([[10], [20], [30], [40]])
print(matrix + col)
```

## Exercise 6: outer Product
```python
a = np.array([1, 2, 3]); b = np.array([10, 20, 30])
print(np.multiply.outer(a, b))
```

## Exercise 7: Aggregation with Axis
```python
arr = np.arange(12).reshape(3, 4)
print("Axis 0:", arr.sum(axis=0))
print("Axis 1:", arr.sum(axis=1))
```

## Exercise 8: Scientific Calculation — Distance Matrix
```python
points = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
dists = np.sqrt(((points[:, np.newaxis] - points[np.newaxis, :])**2).sum(axis=2))
print(dists)
```

## Exercise 9: clip and where
```python
arr = np.array([-10, -5, 0, 5, 10, 15, 20])
print("Clip:", np.clip(arr, 0, 10))
print("Where:", np.where(arr < 0, 0, np.where(arr > 10, 10, arr)))
```

## Exercise 10: Challenge — Mandelbrot Set Step
```python
X, Y = np.meshgrid(np.linspace(-2, 1, 500), np.linspace(-1.5, 1.5, 500))
c = X + 1j*Y; z = np.zeros_like(c)
for _ in range(50): z = z**2 + c
print("Points in set:", np.sum(np.abs(z) <= 2))
```
