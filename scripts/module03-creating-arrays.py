"""
Module 3: Creating Arrays
Array creation: zeros, ones, empty, full, arange, linspace, eye, identity, random
"""
import numpy as np
import numpy.ma as ma
import time

print("="*60)
print("MODULE 3: CREATING ARRAYS")
print("="*60)

# 1. From sequences
print("\n--- From Sequences ---")
print("From list:", np.array([1, 2, 3, 4, 5]))
print("From tuple:", np.array((10, 20, 30)))
print("2D from lists:\n", np.array([[1, 2, 3], [4, 5, 6]]))
print("With dtype:", np.array([1, 2, 3], dtype=np.float32))

# 2. Convenience functions
print("\n--- Convenience Functions ---")
print("zeros(5):", np.zeros(5))
print("zeros((3,4)):\n", np.zeros((3, 4), dtype=int))
print("ones(5):", np.ones(5))
print("ones((2,3)):\n", np.ones((2, 3), dtype=np.int32))

# empty performance
n = 10_000_000
start = time.perf_counter()
z = np.zeros(n)
print(f"np.zeros:  {time.perf_counter() - start:.4f}s")
start = time.perf_counter()
e = np.empty(n)
print(f"np.empty:  {time.perf_counter() - start:.4f}s")

print("full(5, 42):", np.full(5, 42))
print("full((3,4), 3.14):\n", np.full((3, 4), 3.14))

# 3. Sequence generators
print("\n--- Sequence Generators ---")
print("arange(10):", np.arange(10))
print("arange(3, 10):", np.arange(3, 10))
print("arange(0, 1, 0.2):", np.arange(0, 1, 0.2))
print("linspace(0, 1, 5):", np.linspace(0, 1, 5))
print("linspace(0, 1, 5, endpoint=False):", np.linspace(0, 1, 5, endpoint=False))
values, step = np.linspace(0, 10, 5, retstep=True)
print(f"linspace with step: values={values}, step={step}")
print("logspace(-3, 3, 7):", np.logspace(-3, 3, 7))

# 4. Identity and diagonal
print("\n--- Identity and Diagonal ---")
print("eye(4):\n", np.eye(4))
print("eye(3, 4):\n", np.eye(3, 4))
print("eye(3, 4, k=1):\n", np.eye(3, 4, k=1))
print("diag([1,2,3]):\n", np.diag([1, 2, 3]))
print("diag with k=1:\n", np.diag([1, 2], k=1))

# 5. Random arrays
print("\n--- Random Arrays ---")
rng = np.random.default_rng(42)
print("Uniform (3x4):\n", rng.random((3, 4)))
print("Uniform [0,10):\n", rng.uniform(0, 10, size=5))
print("Integers [0,100):", rng.integers(0, 100, size=10))
print("Normal (mean=0, std=1):", rng.normal(0, 1, size=5))
print("Binomial (n=10, p=0.5):", rng.binomial(n=10, p=0.5, size=10))
print("Poisson (lam=3):", rng.poisson(lam=3, size=10))
print("Permutation of 5:", rng.permutation(5))
print("Choice with weights:", rng.choice(['a','b','c'], size=10, p=[0.5, 0.3, 0.2]))

# 6. Structured arrays
print("\n--- Structured Arrays ---")
dtype = np.dtype([('name', 'U20'), ('age', 'i4'), ('height', 'f8'), ('active', 'b')])
people = np.array([
    ('Alice', 28, 1.65, True), ('Bob', 35, 1.80, False), ('Charlie', 22, 1.75, True)
], dtype=dtype)
print("People:\n", people)
print("Names:", people['name'])
print("Ages:", people['age'])
print("Person 1:", people[1])

# 7. Masked arrays
print("\n--- Masked Arrays ---")
data = np.array([1.0, 2.0, -9999, 4.0, 5.0])
masked_arr = ma.masked_equal(data, -9999)
print("Masked array:", masked_arr)
print("Sum (masked):", masked_arr.sum())
print("Mean (masked):", masked_arr.mean())

# Satellite cloud mask demo
satellite_band = np.random.normal(0.4, 0.1, (100, 100))
cloud_mask = np.random.random((100, 100)) > 0.8
clean_band = ma.masked_array(satellite_band, mask=cloud_mask)
print(f"\nCloud-free pixels: {clean_band.count()}")
print(f"Mean reflectance: {clean_band.mean():.3f}")

print("\nModule 3 complete!")
