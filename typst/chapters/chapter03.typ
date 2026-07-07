#import "../macros.typ": code-block

== From Lists and Tuples
```python
arr = np.array([[1, 2, 3], [4, 5, 6]])
```

== Ones, Zeros, and Full
```python
np.zeros((3, 4))     # all zeros
np.ones((2, 2, 3))   # all ones
np.full((3, 3), 7)   # constant value
```

== Identity and Diagonal
```python
np.eye(5)            # 5x5 identity
np.identity(4)       # 4x4 identity
np.diag([1, 2, 3])   # diagonal matrix
```

== Sequential Arrays
```python
np.arange(0, 10, 2)      # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)     # [0.0, 0.25, 0.5, 0.75, 1.0]
np.logspace(-1, 1, 5)    # logarithmic spacing
```

== Random Arrays
```python
np.random.rand(3, 4)              # uniform [0, 1)
np.random.randn(100)              # standard normal
np.random.randint(0, 10, (3, 3))  # random integers
```

== Copying Shape
```python
np.zeros_like(arr)    # zeros matching shape/dtype
np.ones_like(arr)     # ones matching shape/dtype
np.empty_like(arr)    # uninitialized
```

== Using fromfunction
```python
np.fromfunction(lambda i, j: i * j, (5, 5), dtype=int)
```

== Meshgrid
```python
X, Y = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
```
