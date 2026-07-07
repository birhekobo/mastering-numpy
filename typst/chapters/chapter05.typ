#import "../macros.typ": code-block, formula-block

== Universal Functions (Ufuncs)
Ufuncs operate element-wise on arrays. Examples:
```python
np.sin(arr), np.cos(arr), np.exp(arr), np.sqrt(arr)
np.add(arr1, arr2), np.multiply(arr1, arr2)
```

== Ufunc Methods
Ufuncs have four methods:
```python
np.add.reduce(arr)          # sum (like arr.sum())
np.add.accumulate(arr)      # cumulative sum
np.multiply.outer(a, b)     # outer product
np.add.reduceat(arr, [2,5]) # reduce at specific points
```

== Broadcasting Rules
NumPy compares shapes *element-wise from the right*:
1. If dimensions differ, the smaller shape is padded with 1s on left
2. Dimensions of size 1 are stretched to match
3. If any dimension differs and neither is 1, error

#formula-block[$upright("shape")_1 = (3, 4, 5)$, $upright("shape")_2 = (4, 5)$ $-->$ $(3, 4, 5)$]

== Broadcasting Examples
```python
arr + 5                       # scalar broadcast
matrix + row_vector           # (M,N) + (N,) → (M,N)
matrix + col_vector           # (M,N) + (M,1) → (M,N)
```

== Aggregation with Axis
```python
arr.sum(axis=0)    # column-wise sum
arr.mean(axis=1)   # row-wise mean
arr.min(axis=None) # global minimum
```

== Key Ufuncs
- Math: `sin, cos, tan, exp, log, sqrt, power, absolute`
- Comparison: `greater, less, equal, logical_and`
- Floating: `floor, ceil, round, trunc, isnan, isinf`
