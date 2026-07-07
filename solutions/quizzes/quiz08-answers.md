# Quiz 08: Random Module — Answer Key

**1. Which module handles random number generation in NumPy?**
**Answer: A) `np.random`**
The `np.random` module provides all random number generation functions.

**2. True or False: Setting `np.random.seed(42)` ensures reproducibility.**
**Answer: True**
Seeding the random number generator produces the same sequence on every run.

**3. Fill in the blank: `vals = np.random.___(5)  # 5 floats in [0, 1)`**
**Answer: rand**
`np.random.rand(5)` returns 5 uniformly distributed floats in [0, 1).

**4. What does `np.random.normal(0, 1, 100)` generate?**
**Answer: C) 100 samples from a standard normal distribution**
Mean=0, standard deviation=1, 100 samples.

**5. True or False: `np.random.randint(10)` returns an integer between 1 and 10.**
**Answer: False**
`np.random.randint(10)` returns integers in [0, 10) — 0 to 9, not 1 to 10.

**6. Fill in the blank: `arr = np.random.___(3, 5)`**
**Answer: rand**
`np.random.rand(3, 5)` creates a 3x5 array with values in [0, 1).

**7. Which function generates samples from a uniform distribution?**
**Answer: A) `np.random.uniform()`**
`np.random.uniform(low, high, size)` draws from a uniform distribution.

**8. True or False: The new Generator API is preferred over legacy RandomState.**
**Answer: True**
`np.random.default_rng()` creates the modern Generator with better algorithms.

**9. Fill in the blank: `rng = np.random.___(42)`**
**Answer: default_rng**
`np.random.default_rng(42)` creates a Generator with seed 42.

**10. What does `np.random.choice([1, 2, 3], size=2)` return?**
**Answer: B) Two random elements with replacement**
By default, `choice` samples with replacement.
