# Quiz 03: Creating Arrays — Answer Key

**1. Which function creates an array filled entirely with zeros?**
**Answer: A) `np.zeros()`**
`np.zeros()` creates an array of zeros with the specified shape.

**2. True or False: `np.arange(5)` creates the array `[0, 1, 2, 3, 4, 5]`.**
**Answer: False**
`np.arange(5)` creates `[0, 1, 2, 3, 4]` — 5 elements starting from 0.

**3. Fill in the blank: `arr = np.___(5)  # creates [1., 1., 1., 1., 1.]`**
**Answer: ones**
`np.ones(5)` creates 5 elements all equal to 1.0.

**4. What does `np.linspace(0, 1, 5)` return?**
**Answer: B) `[0.0, 0.25, 0.5, 0.75, 1.0]`**
`linspace` returns evenly spaced numbers, including both endpoints.

**5. True or False: `np.eye(3)` creates a 3x3 identity matrix.**
**Answer: True**
`np.eye(3)` returns a 3x3 matrix with ones on the diagonal.

**6. Fill in the blank: `arr = np.___((2, 3))  # 2x3 random values in [0, 1)`**
**Answer: random.rand**
`np.random.rand(2, 3)` creates uniformly distributed random values.

**7. Which function creates an array without initializing entries?**
**Answer: B) `np.empty()`**
`np.empty()` allocates memory but does not initialize it (contents are arbitrary).

**8. True or False: `np.full((2, 2), 7)` creates a 2x2 array of 7s.**
**Answer: True**
`np.full()` fills the entire array with the specified constant.

**9. Fill in the blank: `arr = np.___(0, 10, 3)  # creates [0, 5, 10]`**
**Answer: linspace**
`np.linspace(0, 10, 3)` creates 3 evenly spaced values from 0 to 10.

**10. What does `np.zeros_like(arr)` do?**
**Answer: A) Creates an array of zeros with the same shape and dtype as `arr`**
`zeros_like` infers shape and dtype from the input array.
