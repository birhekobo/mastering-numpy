# Module 4: Indexing and Slicing — Solutions

## Exercise 1: Basic Indexing
```python
arr = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print(arr[1, 1])  # 50
```

## Exercise 2: Row and Column Slicing
```python
arr = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print(arr[0:2, 1:3])
```

## Exercise 3: Stepped Slicing
```python
arr = np.arange(20)
print(arr[1::3])
```

## Exercise 4: Fancy Indexing
```python
arr = np.arange(10, 20)
print(arr[[0, 3, 7, 9]])
```

## Exercise 5: Boolean Masking
```python
arr = np.array([12, 25, 8, 17, 30, 5, 22])
print(arr[arr > 15])
```

## Exercise 6: Conditional Replacement
```python
arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
arr[arr % 2 == 0] = -1
print(arr)
```

## Exercise 7: Image-Like Data Extraction
```python
np.random.seed(42)
img = np.random.randint(0, 256, (6, 6))
print("Center 2x2 block:\n", img[2:4, 2:4])
```

## Exercise 7: where() Function
```python
arr = np.array([-5, 3, -1, 8, -2, 7])
print(np.where(arr < 0, 0, arr))
```

## Exercise 8: 2D Boolean Masking
```python
np.random.seed(42)
arr = np.random.randint(0, 100, (5, 5))
mask = (arr > 20) & (arr < 60)
print("Values:", arr[mask])
print("Count:", mask.sum())
```

## Exercise 9: Diagonal Extraction
```python
arr = np.arange(1, 26).reshape(5, 5)
print("Main diagonal:", arr[range(5), range(5)])
print("Anti-diagonal:", arr[range(5), range(4, -1, -1)])
```

## Exercise 10: 3D Array Indexing
```python
arr = np.random.randint(0, 100, (3, 4, 5))
print("Shape of extracted slice:", arr[1].shape)
```

## Exercise 11: Challenge — Checkerboard
```python
arr = np.zeros((8, 8), dtype=int)
arr[::2, ::2] = 1
arr[1::2, 1::2] = 1
print(arr)
```
