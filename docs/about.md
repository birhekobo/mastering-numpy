# About This Course

## 📖 Course Description

**Mastering NumPy** is a comprehensive, project-driven course designed to take you from a beginner with Python fundamentals to a confident practitioner of numerical computing using NumPy. The course spans **15 modules**, **10 real-world projects**, **15 quizzes**, and **5 graded assignments**, culminating in a capstone assessment that integrates everything you've learned.

```{admonition} The NumPy Philosophy
:class: tip
> "NumPy is the fundamental package for scientific computing in Python. It provides a high-performance multidimensional array object and tools for working with these arrays."
> — *NumPy Documentation*
```

NumPy underpins nearly every data science and scientific computing library in Python — pandas, SciPy, scikit-learn, TensorFlow, PyTorch, xarray, rasterio, and more. **Mastering NumPy means mastering the computational engine that powers modern Python data science.**

---

## 🎯 Who This Course Is For

<div class="grid-cards">

<div class="card">
<div class="card-icon">🐍</div>
<h4>Python Developers</h4>
<p>Want to level up from lists and loops to fast, vectorized array computing.</p>
</div>

<div class="card">
<div class="card-icon">📊</div>
<h4>Data Scientists & Analysts</h4>
<p>Need a solid foundation in NumPy before or alongside pandas, scikit-learn, and deep learning frameworks.</p>
</div>

<div class="card">
<div class="card-icon">🌍</div>
<h4>Remote Sensing & GIS Analysts</h4>
<p>Work with raster data, satellite imagery, DEMs, and environmental datasets using NumPy-powered geospatial libraries.</p>
</div>

<div class="card">
<div class="card-icon">🔬</div>
<h4>Researchers & Academics</h4>
<p>Perform numerical simulations, statistical analysis, and signal/image processing efficiently.</p>
</div>

<div class="card">
<div class="card-icon">🎓</div>
<h4>Students</h4>
<p>Learning scientific computing as part of engineering, data science, physics, or environmental science programs.</p>
</div>

<div class="card">
<div class="card-icon">🔄</div>
<h4>Career Changers</h4>
<p>Transitioning into data science or scientific programming roles who want structured, hands-on training.</p>
</div>

</div>

---

## 📋 Prerequisites

```{admonition} Prerequisite Check
:class: warning
Before starting this course, ensure you have:
```

| Area | Required | Details |
|------|----------|---------|
| **Python Basics** | ✅ **Essential** | Variables, data types, lists, tuples, dictionaries, functions, `for`/`while` loops, `if`/`elif`/`else`, importing modules |
| **Python Intermediate** | ⭐ Recommended | List comprehensions, lambda functions, `map`/`filter`, file I/O, basic `matplotlib` |
| **Mathematics** | ✅ **Essential** | High school algebra, basic trigonometry, summation notation |
| **Linear Algebra** | ⭐ Recommended | Vectors, matrices, dot products, matrix multiplication — *taught from scratch in Module 7* |
| **Statistics** | ⭐ Recommended | Mean, median, standard deviation, distributions — *taught from scratch in Module 6* |
| **Jupyter Notebook** | ❌ Not required | Full setup guide provided in [Getting Started](getting-started.md) |

### Self-Assessment Quiz

If you're unsure about your Python readiness, try writing a short script that:

- [ ] Creates a list of 10 numbers
- [ ] Computes the sum and average using a `for` loop
- [ ] Writes a function that returns the square of each element
- [ ] Imports `math` and uses `math.sqrt()`

If you can do all four, you're ready. If not, consider reviewing Python fundamentals first.

---

## 🏆 Learning Outcomes

After completing this course, you will be able to:

### Core NumPy Skills

| # | Outcome | Assessed By |
|---|---------|-------------|
| 1 | Create NumPy arrays from Python lists, tuples, files, and built-in functions (`np.zeros`, `np.ones`, `np.arange`, etc.) | Module exercises & quiz |
| 2 | Index, slice, and use fancy indexing with 1D, 2D, and n-dimensional arrays | Assignments 1–2 |
| 3 | Reshape, transpose, concatenate, split, and broadcast arrays | Module quiz |
| 4 | Use universal functions (ufuncs) for element-wise and reduction operations | Assignment 3 |
| 5 | Compute descriptive statistics (mean, std, percentiles, correlations) | Module quiz |
| 6 | Perform matrix operations, eigenvalue decompositions, and solve linear systems | Assignment 4 |
| 7 | Generate random numbers from distributions and run Monte Carlo simulations | Module quiz |
| 8 | Read/write data from CSV, binary, and NumPy native formats | Assignment 5 |
| 9 | Profile and optimize NumPy code; use Numba for JIT acceleration | Module quiz |

### Applied Skills

| # | Outcome | Project |
|---|---------|---------|
| 10 | Process satellite imagery (multispectral arrays, band math, NDVI) | Project 5–6 |
| 11 | Analyze climate and rainfall trends using real-world raster data | Projects 1–3 |
| 12 | Process DEMs for slope, aspect, and hydrological analysis | Projects 4, 8 |
| 13 | Build ML data pipelines (train/test split, normalization, feature scaling) | Project 10 |
| 14 | Create publication-quality visualizations from NumPy arrays | Project 9 |
| 15 | Integrate NumPy with SciPy, pandas, xarray, rasterio, and GDAL | Module 14 |

---

## 🧑‍🏫 Teaching Approach

### Philosophy

This course follows a **scaffolded, project-based learning** model:

```{admonition} Our Teaching Principles
:class: info
1. **Learn by doing** — every concept is immediately applied in code.
2. **Start concrete, go abstract** — build intuition with small examples, then formalize.
3. **Real data, real projects** — use actual environmental and scientific datasets.
4. **Immediate feedback** — quizzes and auto-graded exercises validate understanding.
5. **Spiral learning** — revisit and deepen concepts across multiple modules.
```

### Each Module Contains

| Component | Purpose |
|-----------|---------|
| 📄 **Concept Guide** | Detailed explanations with code snippets and math |
| 📓 **Jupyter Notebook** | Interactive, runnable version of the concept guide |
| ✏️ **Exercises** | 8–12 practice problems of increasing difficulty |
| ✅ **Quiz** | 10 multiple-choice and short-answer questions |
| 🔗 **Further Reading** | Links to NumPy docs, research papers, and tutorials |

### Projects and Assessments

- **10 projects** — each scoped to 3–8 hours of work, with starter notebooks and rubrics
- **5 weekly assignments** — graded, with detailed feedback
- **Mid-course assessment** — covers Modules 1–7
- **Final capstone** — integrates all 15 modules

---

## 📦 About NumPy

### What is NumPy?

NumPy (Numerical Python) is the foundational library for numerical computing in Python. At its core is the **ndarray** — an n-dimensional, homogeneous array object that enables fast, vectorized operations.

```python
import numpy as np

# Python list approach (slow)
a = [1, 2, 3, 4, 5]
b = [x ** 2 for x in a]          # 5.2 µs

# NumPy approach (fast)
a_np = np.array([1, 2, 3, 4, 5])
b_np = a_np ** 2                   # 0.6 µs — ~9x faster
```

### Why NumPy?

- **Performance:** Up to 50× faster than Python lists due to C-level implementation and contiguous memory layout.
- **Convenience:** Vectorized operations eliminate explicit loops.
- **Broadcasting:** Operate on arrays of different shapes without manual reshaping.
- **Ecosystem:** The foundation for pandas, SciPy, scikit-learn, TensorFlow, PyTorch, OpenCV, rasterio, and 200+ other libraries.
- **Open source:** BSD-licensed, community-driven, actively maintained since 2005.

### Performance Comparison

| Operation | Python List (100k elements) | NumPy Array (100k elements) | Speedup |
|-----------|---------------------------|---------------------------|---------|
| Element-wise square | 7.2 ms | 0.08 ms | **90×** |
| Sum of all elements | 3.1 ms | 0.04 ms | **78×** |
| Dot product (2 vectors) | — | 0.02 ms | N/A |
| Matrix multiply (100×100) | — | 0.3 ms | N/A |
| Sort | 28 ms | 1.2 ms | **23×** |

### The NumPy Ecosystem

NumPy integrates seamlessly with the broader scientific Python ecosystem:

<div align="center">

| Library | Domain | Built on NumPy |
|---------|--------|:---:|
| **SciPy** | Scientific computing | ✅ |
| **pandas** | Data analysis | ✅ |
| **Matplotlib** | Visualization | ✅ |
| **scikit-learn** | Machine learning | ✅ |
| **TensorFlow / PyTorch** | Deep learning | ✅ (array-compatible) |
| **xarray** | Labeled arrays | ✅ |
| **rasterio** | Geospatial rasters | ✅ |
| **OpenCV** | Computer vision | ✅ |
| **Dask** | Parallel computing | ✅ |
| **Numba** | JIT compilation | ✅ |

</div>

```{admonition} NumPy Version
:class: tip
This course targets **NumPy ≥ 1.26**. Key features from recent releases (e.g., `np.string_dtype` in 2.0, improved FFT, random BitGenerator enhancements) are covered where relevant.
```

---

## 🧪 How This Course Is Structured

```
Mastering NumPy/
├── docs/                      # Course website (MkDocs Material)
│   ├── index.md               # Homepage
│   ├── about.md               # This page
│   ├── syllabus.md            # Week-by-week breakdown
│   ├── getting-started.md     # Setup guide
│   ├── modules/               # 15 concept guides
│   ├── projects/              # 10 project descriptions
│   ├── exercises/             # Module exercises
│   ├── quizzes/               # Module quizzes
│   ├── assignments/           # 5 graded assignments
│   ├── assessments/           # Mid-course + final capstone
│   └── assets/                # CSS, JS
├── notebooks/                 # Jupyter notebooks (one per module)
├── datasets/                  # Sample datasets (small-medium)
├── slides/                    # Presentation slides
└── mkdocs.yml                 # Site configuration
```

```{admonition} Ready to begin?
:class: info
Head over to the [Getting Started](getting-started.md) page to set up your environment, or jump straight to the [Syllabus](syllabus.md) to plan your journey.
```
