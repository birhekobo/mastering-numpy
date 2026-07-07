# Module 2: NumPy Array Basics — Solutions

## Exercise 1: Scalar to 0-D Array
```python
arr = np.array(42)
print("Value:", arr.item())
print("ndim:", arr.ndim)
print("shape:", arr.shape)
```

## Exercise 2: 1-D, 2-D, and 3-D Arrays
```python
print("1-D shape:", np.ones(5).shape)
print("2-D shape:", np.ones((3, 4)).shape)
print("3-D shape:", np.ones((2, 3, 4)).shape)
```

## Exercise 3: dtype Exploration
```python
arr = np.array([1, 2, 3])
print("int64 -> float64:", arr.astype(np.float64))
print("int64 -> complex128:", arr.astype(np.complex128))
print("int64 -> bool:", arr.astype(bool))
```

## Exercise 4: Memory Size Calculation
```python
arr = np.ones((100, 100), dtype=np.int32)
print("Bytes:", arr.nbytes)
print("KB:", arr.nbytes / 1024)
```

## Exercise 5: Changing dtype — Precision Loss
```python
arr = np.array([1.5, 2.7, 3.9])
print("Original:", arr)
print("As int32:", arr.astype(np.int32))
```

## Exercise 6: Inspecting Array Flags
```python
arr = np.array([[1, 2], [3, 4]])
print(arr.flags)
```

## Exercise 7: itemsize and nbytes
```python
arr = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
print("itemsize:", arr.itemsize)
print("nbytes:", arr.nbytes)
print("size:", arr.size)
print("Check:", arr.nbytes == arr.size * arr.itemsize)
```

## Exercise 8: View vs Copy
```python
arr = np.arange(12).reshape(3, 4)
sub = arr[0:2, 0:2]
sub[0, 0] = 99
print(arr); print(sub); print("Is sub a view?", sub.base is arr)
```

## Exercise 9: Structured Array
```python
dtype = np.dtype([('name', 'U10'), ('age', 'i4'), ('height', 'f8')])
data = np.array([('Alice', 25, 1.65), ('Bob', 30, 1.8), ('Carol', 22, 1.7)], dtype=dtype)
print(data)
print("Ages:", data['age'])
```

## Exercise 10: Challenge — Memory Efficient Storage
```python
arr64 = np.random.rand(1_000_000)
arr32 = arr64.astype(np.float32)
print(f"float64 memory: {arr64.nbytes / 1024**2:.2f} MB")
print(f"float32 memory: {arr32.nbytes / 1024**2:.2f} MB")
print(f"Savings: {(arr64.nbytes - arr32.nbytes) / 1024**2:.2f} MB")
print(f"Sum64: {arr64.sum():.3f}  Sum32: {arr32.sum():.3f}")
print(f"Difference: {abs(arr64.sum() - arr32.sum()):.3f}")
```
