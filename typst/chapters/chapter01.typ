#import "../macros.typ": code-block, admonition, exercise-block

== What is NumPy?
NumPy (Numerical Python) is the foundational library for scientific computing in Python. It provides the *ndarray* — a homogeneous multidimensional array object — along with efficient element-wise operations, broadcasting, linear algebra, and random number generation.

== Key Features
- Fast vectorized operations (C-level implementations)
- Broadcasting for arithmetic on different-shaped arrays
- Universal functions (ufuncs) for element-wise math
- Comprehensive linear algebra and statistics
- Integration with C/C++/Fortran code

== Creating Your First Array
```python
import numpy as np
arr = np.array([10, 20, 30, 40, 50])
print(arr)
```

#code-block[
import numpy as np
arr = np.array([10, 20, 30, 40, 50])
print(arr)
]

== Array Attributes
Every ndarray has key attributes: `.shape`, `.ndim`, `.size`, `.dtype`, `.itemsize`, `.nbytes`.

== Basic Arithmetic
Operations are element-wise by default:
```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a + b)  # [5 7 9]
print(a * b)  # [4 10 18]
```

== Import Convention
The standard convention is `import numpy as np`.

== Review
NumPy's ndarray is faster, more memory-efficient, and more convenient than Python lists for numerical work. All major scientific Python libraries build upon it.
