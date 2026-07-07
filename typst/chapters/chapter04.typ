#import "../macros.typ": code-block

== Basic Indexing
```python
arr = np.array([[10, 20, 30], [40, 50, 60]])
arr[0, 1]   # 20
arr[1]      # [40, 50, 60]
```

== Slicing
Syntax: `start:stop:step`
```python
arr[0:2, 1:3]    # first 2 rows, columns 1-2
arr[::-1]        # reversed array
arr[::2, ::2]    # every other element
```

== Fancy Indexing
Using integer arrays to select elements:
```python
arr[[0, 2, 4]]       # elements at indices 0, 2, 4
arr[[0, 1], [2, 3]]  # (0,2) and (1,3)
```

== Boolean Masking
```python
mask = arr > 15
arr[mask]               # values > 15
arr[arr % 2 == 0] = -1  # replace evens
```

== The Ellipsis
`...` expands to as many `:` as needed:
```python
arr[..., 0]    # first column of all dimensions
```

== np.where
```python
np.where(arr < 0, 0, arr)        # replace negatives with 0
np.where(condition, x, y)        # element-wise conditional
```

== Checkerboard Pattern
```python
arr = np.zeros((8, 8), dtype=int)
arr[::2, ::2] = 1
arr[1::2, 1::2] = 1
```
