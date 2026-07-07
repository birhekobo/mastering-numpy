# Quiz 03: Creating Arrays

**Module 3** | 10 Questions

---

**1. Which function creates an array filled entirely with zeros?**

A) `np.zeros()`  
B) `np.empty()`  
C) `np.null()`  
D) `np.blank()`

---

**2. True or False: `np.arange(5)` creates the array `[0, 1, 2, 3, 4, 5]`.**

---

**3. Fill in the blank:**

```python
arr = np.___(5)   # creates array [1., 1., 1., 1., 1.]
```

---

**4. What does `np.linspace(0, 1, 5)` return?**

A) `[0.0, 0.2, 0.4, 0.6, 0.8]`  
B) `[0.0, 0.25, 0.5, 0.75, 1.0]`  
C) `[0, 1, 2, 3, 4]`  
D) `[0.0, 0.5, 1.0, 1.5, 2.0]`

---

**5. True or False: `np.eye(3)` creates a 3x3 identity matrix.**

---

**6. Fill in the blank:**

```python
arr = np.___((2, 3))   # creates a 2x3 array of random values in [0, 1)
```

---

**7. Which function creates an array without initializing its entries?**

A) `np.zeros()`  
B) `np.empty()`  
C) `np.blank()`  
D) `np.uninit()`

---

**8. True or False: `np.full((2, 2), 7)` creates a 2x2 array where every element is 7.**

---

**9. Fill in the blank:**

```python
arr = np.___(0, 10, 3)   # creates [0, 5, 10]
```

---

**10. What does `np.zeros_like(arr)` do?**

A) Creates an array of zeros with the same shape and dtype as `arr`  
B) Creates an array of zeros with the same values as `arr`  
C) Creates an array of zeros with the opposite shape of `arr`  
D) Creates an array of zeros larger than `arr`

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. False  3. ones  4. B  5. True  6. random.rand  7. B  8. True  9. linspace  10. A
```
