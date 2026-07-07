# Module 9: Reshaping, Combining, and Splitting — Solutions

## Exercise 1: reshape
```python
arr = np.arange(20).reshape(4, 5)
print(arr)
```

## Exercise 2: reshape vs resize
```python
arr = np.arange(12)
print("reshape (3,4):\n", arr.reshape(3, 4))
print("resize (4,4):\n", np.resize(arr, (4, 4)))
```

## Exercise 3: ravel and flatten
```python
arr = np.array([[1, 2, 3], [4, 5, 6]])
print("ravel:", arr.ravel())
print("flatten:", arr.flatten())
print("ravel shares memory?", np.shares_memory(arr.ravel(), arr))
print("flatten shares memory?", np.shares_memory(arr.flatten(), arr))
```

## Exercise 4: concatenate
```python
a = np.array([[1, 2], [3, 4]]); b = np.array([[5, 6]])
print(np.concatenate([a, b], axis=0))
```

## Exercise 5: hstack and vstack
```python
a = np.array([1, 2, 3]); b = np.array([4, 5, 6])
print("hstack:", np.hstack([a, b]))
print("vstack:\n", np.vstack([a, b]))
```

## Exercise 6: column_stack and row_stack
```python
a = np.array([1, 2, 3]); b = np.array([4, 5, 6])
print("column_stack:\n", np.column_stack([a, b]))
print("row_stack:\n", np.row_stack([a, b]))
```

## Exercise 7: split
```python
arr = np.arange(10)
parts = np.split(arr, 5)
for p in parts: print(p)
```

## Exercise 8: vsplit and hsplit
```python
arr = np.arange(24).reshape(4, 6)
print("vsplit:", [x.shape for x in np.vsplit(arr, 2)])
print("hsplit:", [x.shape for x in np.hsplit(arr, 3)])
```

## Exercise 9: sort and argsort
```python
arr = np.array([45, 12, 78, 34, 23, 56, 89, 11])
print("Sorted:", np.sort(arr))
print("Indices:", np.argsort(arr))
```

## Exercise 10: lexsort
```python
names = np.array(['Alice', 'Bob', 'Charlie', 'Alice', 'Bob'])
scores = np.array([85, 92, 78, 90, 88])
idx = np.lexsort((scores, names))
for i in idx: print(names[i], scores[i])
```

## Exercise 11: Challenge — Transpose and Axis Swap
```python
arr = np.arange(24).reshape(2, 3, 4)
print("Original shape:", arr.shape)
print("transpose(2,1,0) shape:", arr.transpose(2, 1, 0).shape)
t = arr.swapaxes(0, 2).swapaxes(1, 2)
print("swapaxes result same shape:", t.shape)
```
