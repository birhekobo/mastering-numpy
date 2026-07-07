# Module 10: Performance and Vectorization — Solutions

## Exercise 1: Python Loop vs NumPy Vectorization
```python
import time
arr = np.arange(1_000_000)
t0 = time.perf_counter(); [x**2 for x in arr]; t1 = time.perf_counter()
t2 = time.perf_counter(); arr**2; t3 = time.perf_counter()
print(f"Loop: {t1-t0:.3f}s, Vectorized: {t3-t2:.3f}s, Speedup: {(t1-t0)/(t3-t2):.0f}x")
```

## Exercise 2: in1d for Set Operations
```python
a = np.arange(0, 10000, 2); b = np.arange(0, 10000, 3)
print("Numbers in both:", np.in1d(a, b).sum())
```

## Exercise 3: Memory Layout
```python
arr = np.random.rand(1000, 1000)
t0 = time.perf_counter(); arr.sum(axis=0); print(f"Axis 0: {time.perf_counter()-t0:.4f}s")
t0 = time.perf_counter(); arr.sum(axis=1); print(f"Axis 1: {time.perf_counter()-t0:.4f}s")
```

## Exercise 4: Broadcasting vs Tile
```python
arr = np.ones((1000, 100)); row = np.ones(100)
t0 = time.perf_counter(); arr + row; print(f"Broadcasting: {time.perf_counter()-t0:.4f}s")
t0 = time.perf_counter(); arr + np.tile(row, (1000, 1)); print(f"Tiling: {time.perf_counter()-t0:.4f}s")
```

## Exercise 5: einsum
```python
A = np.random.rand(100, 50); B = np.random.rand(50, 200)
t0 = time.perf_counter(); A @ B; print(f"dot: {time.perf_counter()-t0:.4f}s")
t0 = time.perf_counter(); np.einsum('ij,jk->ik', A, B); print(f"einsum: {time.perf_counter()-t0:.4f}s")
```

## Exercise 6: Vectorized Conditional with np.where
```python
arr = np.random.rand(10_000_000)
t0 = time.perf_counter(); np.where(arr > 0.5, 1, 0); print(f"np.where: {time.perf_counter()-t0:.4f}s")
```

## Exercise 7: Stride Tricks — Sliding Window
```python
arr = np.arange(20)
windows = np.lib.stride_tricks.sliding_window_view(arr, 4)
print(windows)
```

## Exercise 8: as_strided (Advanced)
```python
arr = np.arange(16).reshape(4, 4)
itemsize = arr.itemsize
blocks = np.lib.stride_tricks.as_strided(arr, shape=(3,3,2,2), strides=(arr.strides[0], arr.strides[1], arr.strides[0], arr.strides[1]))
print("First 2x2 block:\n", blocks[0,0])
print("Shares memory?", np.shares_memory(blocks, arr))
```

## Exercise 9: Vectorized String Operations
```python
names = np.array(['alice', 'bob', 'charlie', 'david'])
capitalized = np.char.capitalize(names)
print(np.char.add('Mr. ', capitalized))
```

## Exercise 10: Challenge — Optimized Distance Matrix
```python
A = np.random.rand(1000, 3); B = np.random.rand(500, 3)
t0 = time.perf_counter()
dists = np.sqrt(((A[:, np.newaxis, :] - B[np.newaxis, :, :])**2).sum(axis=2))
t1 = time.perf_counter()
print(f"Broadcasting: {t1-t0:.4f}s")
```
