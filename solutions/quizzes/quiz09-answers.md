# Quiz 09: Array Manipulation — Answer Key

**1. Which function changes the shape of an array?**
**Answer: A) `np.reshape()`**
`np.reshape()` returns a new view (when possible) with the specified shape.

**2. True or False: `np.concatenate()` joins arrays along an existing axis.**
**Answer: True**
`np.concatenate()` joins a sequence of arrays along a specified axis.

**3. Fill in the blank: `result = np.___(arr1, arr2)  # stacks vertically`**
**Answer: vstack**
`np.vstack()` stacks arrays vertically (row-wise).

**4. What does `np.split()` do?**
**Answer: A) Divides an array into multiple sub-arrays**
`np.split()` breaks an array into equal-sized chunks.

**5. True or False: `np.flatten()` returns a copy, `np.ravel()` returns a view.**
**Answer: True**
`flatten()` always copies; `ravel()` returns a view when possible.

**6. Fill in the blank: `reshaped = np.___(arr, newshape)`**
**Answer: reshape**
`np.reshape(arr, newshape)` changes shape without changing data.

**7. Which function returns the transpose of an array?**
**Answer: A) `np.transpose()`**
`np.transpose()` or `.T` returns the transpose.

**8. True or False: `np.hstack()` stacks arrays horizontally.**
**Answer: True**
`np.hstack()` stacks arrays along the second axis (column-wise).

**9. Fill in the blank: `expanded = np.___(arr, axis=1)`**
**Answer: expand_dims**
`np.expand_dims(arr, axis=1)` inserts a new axis at position 1.

**10. What does `np.unique()` return?**
**Answer: A) Sorted unique elements**
`np.unique()` returns the sorted unique values of an array.
