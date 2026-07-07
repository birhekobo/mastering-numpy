#import "../macros.typ": code-block, admonition

== The ndarray Structure
An ndarray is a homogeneous collection of elements identified by a tuple of *non-negative integers*. Each ndarray has:
- *Data pointer*: raw memory address
- *Data type (dtype)*: type of each element
- *Shape*: tuple of dimension sizes
- *Strides*: bytes to step in each dimension

== Array Dimensions
- *0-D*: scalar array (single value)
- *1-D*: vector (e.g., `shape (5,)`)
- *2-D*: matrix (e.g., `shape (3, 4)`)
- *3-D*: tensor (e.g., `shape (2, 3, 4)`)

== Data Types
Common dtypes: `int32`, `int64`, `float32`, `float64`, `complex128`, `bool`, `object`, `string_`.

== Memory Layout
- *C-contiguous (row-major)*: last index changes fastest
- *Fortran-contiguous (column-major)*: first index changes fastest

== Views vs Copies
*Slicing* returns a *view* (shares memory). *Fancy indexing* and *boolean indexing* return *copies*.
```python
arr = np.arange(12).reshape(3, 4)
view = arr[0:2, 0:2]    # view — modifying affects original
copy = arr[[0, 1]][:, [0, 1]]  # copy — modifying does not
```

== Structured Arrays
Allow compound dtypes:
```python
dtype = np.dtype([('name', 'U10'), ('age', 'i4')])
data = np.array([('Alice', 25), ('Bob', 30)], dtype=dtype)
```
