# Quiz 08: Random Module

**Module 8** | 10 Questions

---

**1. Which module in NumPy handles random number generation?**

A) `np.random`  
B) `np.rand`  
C) `np.stochastic`  
D) `np.rng`

---

**2. True or False: Calling `np.random.seed(42)` before generating random numbers ensures reproducibility.**

---

**3. Fill in the blank:**

```python
vals = np.random.___(5)   # returns 5 random floats in [0, 1)
```

---

**4. What does `np.random.normal(0, 1, 100)` generate?**

A) 100 random integers  
B) 100 samples from a uniform distribution  
C) 100 samples from a standard normal distribution  
D) 100 samples from a binomial distribution

---

**5. True or False: `np.random.randint(10)` returns a random integer between 1 and 10 inclusive.**

---

**6. Fill in the blank:**

```python
arr = np.random.___(3, 5)   # creates a 3x5 array of random values in [0, 1)
```

---

**7. Which function generates random samples from a uniform distribution?**

A) `np.random.uniform()`  
B) `np.random.uniform_dist()`  
C) `np.random.even()`  
D) `np.random.flat()`

---

**8. True or False: The new Generator API (`np.random.default_rng()`) is now preferred over the legacy RandomState.**

---

**9. Fill in the blank:**

```python
rng = np.random.___(42)   # creates a Generator with a fixed seed
```

---

**10. What does `np.random.choice([1, 2, 3], size=2)` return?**

A) A 2x2 array of numbers from 1 to 3  
B) Two random elements from the list with replacement  
C) Two random elements from the list without replacement  
D) The first two elements of the list

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. True  3. rand  4. C  5. False  6. rand  7. A  8. True  9. default_rng  10. B
```
