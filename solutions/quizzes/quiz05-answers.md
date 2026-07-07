# Quiz 05: Math Operations — Answer Key

**1. What does `np.add(arr1, arr2)` perform?**
**Answer: A) Element-wise addition of two arrays**
`np.add` is a universal function that adds arrays element-wise.

**2. True or False: Broadcasting allows arithmetic between arrays of different shapes.**
**Answer: True**
Broadcasting enables NumPy to work with arrays of different shapes under specific rules.

**3. Fill in the blank: `result = np.___(arr)  # returns [1., 2., 3., 4.]`**
**Answer: sqrt**
`np.sqrt([1, 4, 9, 16])` computes the element-wise square root.

**4. What is broadcasting?**
**Answer: B) A NumPy feature that enables operations on arrays with different shapes**
Broadcasting virtually replicates smaller arrays to match larger ones without copying data.

**5. True or False: `arr1 * arr2` performs element-wise multiplication.**
**Answer: True**
The `*` operator is element-wise; matrix multiplication uses `@`.

**6. Fill in the blank: `result = np.___(arr1, arr2)  # matrix multiplication`**
**Answer: matmul (or dot)**
`np.matmul()` or `np.dot()` performs matrix multiplication.

**7. Which universal function computes the exponential?**
**Answer: A) `np.exp()`**
`np.exp(x)` computes e^x for each element.

**8. True or False: Universal functions operate element-wise.**
**Answer: True**
Ufuncs apply the operation to each element independently.

**9. Fill in the blank: `result = np.___(angles)  # returns [0., 1.]`**
**Answer: sin**
`np.sin([0, pi/2])` returns `[0., 1.]`.

**10. What does `arr.sum()` do compared to `np.sum(arr)`?**
**Answer: A) Both compute the sum; one is a method, the other a function**
`arr.sum()` calls the array method; `np.sum(arr)` calls the function — they are equivalent.
