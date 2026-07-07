# Quiz 04: Indexing and Slicing — Answer Key

**1. How do you access the third element of a 1D NumPy array?**
**Answer: B) `arr[2]`**
Python/NumPy uses 0-based indexing, so the third element is at index 2.

**2. True or False: Slicing a NumPy array returns a view of the original data.**
**Answer: True**
Basic slicing produces views that share memory with the original array.

**3. Fill in the blank: `sub = arr[1:5:2]  # step size is ___`**
**Answer: 2**
The step size 2 means every other element from index 1 to 4.

**4. What is fancy indexing in NumPy?**
**Answer: A) Indexing using boolean masks or integer arrays**
Fancy indexing uses integer arrays or boolean masks for element selection.

**5. True or False: Boolean indexing returns a copy.**
**Answer: True**
Boolean indexing and fancy indexing both return copies, not views.

**6. Fill in the blank: `result = arr[arr ___ 3]  # elements > 3`**
**Answer: >**
`arr[arr > 3]` uses boolean masking to select elements greater than 3.

**7. What does `arr[[1, 3, 4]]` return?**
**Answer: A) Elements at indices 1, 3, and 4**
This is fancy indexing with an integer array.

**8. True or False: The ellipsis (`...`) is equivalent to as many colons as needed.**
**Answer: True**
`...` expands to `:` for all remaining dimensions.

**9. Fill in the blank: `col = arr[:, ___]  # second column`**
**Answer: 1**
`arr[:, 1]` selects all rows and the second column (index 1).

**10. How do you select the top-left 2x2 submatrix from a 4x4 array?**
**Answer: A) `arr[0:2, 0:2]`**
Rows 0-1 and columns 0-1 extract the top-left 2x2 block.
