# Quiz 02: NumPy Arrays — Answer Key

**1. What is the shape of a 1D array containing 5 elements?**
**Answer: B) (5,)**
A 1D array with 5 elements has shape `(5,)` — the trailing comma distinguishes it from a scalar expression.

**2. True or False: NumPy ndarrays are mutable.**
**Answer: True**
Elements of an ndarray can be modified after creation using indexing or slicing.

**3. Fill in the blank: `print(arr.___)  # outputs: int64`**
**Answer: dtype**
`arr.dtype` returns the data type of the array elements.

**4. Which attribute returns the number of dimensions of an ndarray?**
**Answer: C) `.ndim`**
`.ndim` gives the number of dimensions (axes) of the array.

**5. True or False: An ndarray is a homogeneous multidimensional array of fixed-size items.**
**Answer: True**
This is the official definition — homogeneous means all elements have the same dtype.

**6. Fill in the blank: `print(arr.___)  # outputs: (2, 2)`**
**Answer: shape**
`arr.shape` returns a tuple of dimension sizes.

**7. Which correctly creates a NumPy array from a list?**
**Answer: A) `np.array([1, 2, 3])`**
`np.array()` is the primary function for creating arrays from Python sequences.

**8. True or False: NumPy arrays use 1-based indexing.**
**Answer: False**
NumPy uses 0-based indexing, like Python.

**9. Fill in the blank: `print(arr.___)  # outputs: 4`**
**Answer: size**
`arr.size` returns the total number of elements.

**10. What does the `.base` attribute indicate?**
**Answer: C) The base object if memory is shared with another array**
`.base` is `None` if the array owns its data; otherwise it points to the source array.
