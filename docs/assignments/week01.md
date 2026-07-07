# Week 01 Assignment: Introduction, Arrays, and Creating Arrays

**Covers Modules 1–3** | Due: [Insert Date]

---

```{admonition} Note
:class: note
Read the assigned modules and complete all problems. Submit a single `.py` or `.ipynb` file.
```

## Problems

### Problem 1 — NumPy Setup (Theory)
Explain what NumPy is and list three advantages it offers over native Python lists for numerical computing.

### Problem 2 — Import Convention
Write the standard import statement for NumPy. Why is the `as np` alias widely adopted?

### Problem 3 — Array Attributes
```python
import numpy as np
arr = np.array([[10, 20, 30], [40, 50, 60]])
```
For the array above, determine:
- `.ndim`
- `.shape`
- `.size`
- `.dtype`

### Problem 4 — Creating Arrays
Create each of the following arrays using the appropriate NumPy function:
1. A 1D array of 10 zeros
2. A 3x3 identity matrix
3. A 2x4 array filled with the value `3.14`
4. An array from `0` to `20` with a step of `2`
5. A 4x5 array of random floats uniformly distributed in `[0, 1)`

### Problem 5 — Data Types
```python
arr = np.array([1, 2, 3, 4, 5])
```
1. What is the default dtype?
2. How would you create the same array with dtype `float32`?
3. Convert `arr` to `float64` using `.astype()`.

### Problem 6 — `linspace` vs `arange`
Generate the following arrays and explain the difference between `np.linspace` and `np.arange`:
1. `np.linspace(0, 10, 5)`
2. `np.arange(0, 10, 2.5)`

### Problem 7 — Broadcasting in Creation
Use `np.full()` in a single line to create a 3x4 array where each row is `[1, 2, 3, 4]`.

---

## Mini-Project — Checkerboard Matrix (Extra Credit)

Create an 8x8 checkerboard pattern using NumPy array creation and slicing. The result should alternate between `0` and `1` like a chess board:

```
[[1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 ...
 [0 1 0 1 0 1 0 1]]
```

```{admonition} Tip
:class: tip
Hint: Start with `np.zeros((8, 8))` and use slicing with step size 2 to fill alternating squares.
```

---

## Submission Guidelines

- Submit a single Python script (`.py`) or Jupyter Notebook (`.ipynb`)
- Include comments explaining your reasoning for theory questions
- Use Markdown cells in notebooks for written answers
- Name format: `Week01_YourName.ext`

## Grading Rubric

| Criteria | Points |
|---|---|
| Problems 1–3 (Theory & Attributes) | 20 pts |
| Problems 4–5 (Array Creation & dtypes) | 25 pts |
| Problem 6 (linspace vs arange) | 10 pts |
| Problem 7 (Broadcasting) | 10 pts |
| Mini-Project | 15 pts |
| Code quality & comments | 10 pts |
| Submission format | 10 pts |
| **Total** | **100 pts** |
```
