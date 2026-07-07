#import "../macros.typ": code-block

== Reshaping
```python
arr.reshape(4, 5)        # new shape, same data
np.reshape(arr, (2, -1)) # -1 infers dimension
```

== Resize vs Reshape
```python
np.resize(arr, (4, 4))   # repeats data to fill shape
arr.reshape(3, 4)        # requires matching element count
```

== Flattening
```python
arr.ravel()              # view (when possible)
arr.flatten()            # always a copy
```

== Concatenation
```python
np.concatenate([a, b], axis=0)     # along existing axis
np.vstack([a, b])                   # vertical (row) stack
np.hstack([a, b])                   # horizontal (column) stack
np.column_stack([a, b])             # stack as columns
np.row_stack([a, b])                # same as vstack
```

== Splitting
```python
np.split(arr, 5)        # into 5 equal parts
np.vsplit(arr, 2)       # vertical split
np.hsplit(arr, 3)       # horizontal split
```

== Sorting
```python
np.sort(arr)                  # sorted copy
arr.sort()                    # in-place sort
np.argsort(arr)               # indices to sort
np.lexsort((scores, names))   # multi-key sort
```

== Transpose and Axis Swap
```python
arr.transpose(2, 1, 0)    # permute axes
arr.swapaxes(0, 2)         # swap two axes
arr.T                      # reverse dimensions
```

== Adding/Removing Axes
```python
np.expand_dims(arr, axis=1)    # insert axis
np.squeeze(arr)                 # remove size-1 axes
```
