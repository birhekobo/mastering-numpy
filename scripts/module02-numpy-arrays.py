"""
Module 2: NumPy Arrays in Depth
ndarray deep dive: 1D/2D/3D arrays, shape, dtype, memory, strides
"""
import numpy as np
import time

print("="*60)
print("MODULE 2: NUMPY ARRAYS IN DEPTH")
print("="*60)

# 1. 1D Arrays (Vectors)
print("\n--- 1D Arrays ---")
vector = np.array([10, 20, 30, 40, 50])
print("1D array:", vector)
print("Shape:", vector.shape)
print("Dimensions:", vector.ndim)
print("Size:", vector.size)
print("Strides:", vector.strides)
print("Index [2]:", vector[2])
print("Slice [1:4]:", vector[1:4])

# 2. 2D Arrays (Matrices)
print("\n--- 2D Arrays ---")
matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("2D array:\n", matrix)
print("Shape:", matrix.shape)
print("Strides:", matrix.strides)
print("Element [1,2]:", matrix[1, 2])
print("Row 0:", matrix[0, :])
print("Column 1:", matrix[:, 1])

# 3. 3D Arrays (Tensors)
print("\n--- 3D Arrays ---")
tensor_3d = np.array([[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                       [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]]])
print("3D shape:", tensor_3d.shape)
print("Dimensions:", tensor_3d.ndim)
print("Strides:", tensor_3d.strides)
print("Element [0,1,2]:", tensor_3d[0, 1, 2])

# 4. Data types and memory comparison
print("\n--- Data Types and Memory ---")
arrays = {
    "int8 (4x4)": np.ones((4, 4), dtype=np.int8),
    "float64 (4x4)": np.ones((4, 4), dtype=np.float64),
    "complex128 (4x4)": np.ones((4, 4), dtype=np.complex128),
    "bool (4x4)": np.ones((4, 4), dtype=bool),
}
for name, arr in arrays.items():
    print(f"{name:20s} | dtype={str(arr.dtype):12s} | itemsize={arr.itemsize:2d} | nbytes={arr.nbytes:4d} | strides={arr.strides}")

# 5. C order vs Fortran order
print("\n--- Memory Layout: C vs Fortran ---")
arr_c = np.array([[1, 2, 3], [4, 5, 6]], order='C')
arr_f = np.array([[1, 2, 3], [4, 5, 6]], order='F')
print("C order contiguous:", arr_c.flags.c_contiguous)
print("F order contiguous:", arr_f.flags.f_contiguous)

# Performance comparison
n = 5000
arr_c = np.ones((n, n), order='C')
arr_f = np.ones((n, n), order='F')

start = time.perf_counter()
arr_c.sum(axis=1)
print(f"C order row sum: {time.perf_counter() - start:.4f}s")

start = time.perf_counter()
arr_f.sum(axis=1)
print(f"F order row sum: {time.perf_counter() - start:.4f}s")

# 6. astype conversion
print("\n--- Type Conversion with astype ---")
arr = np.array([1.5, 2.7, 3.9])
print("Original dtype:", arr.dtype)
print("To int32:", arr.astype(np.int32))
print("To float16:", arr.astype(np.float16))
print("To uint8:", arr.astype(np.uint8))

# 7. Building common matrices
print("\n--- Common Matrices ---")
print("Identity (4x4):\n", np.eye(4))
print("Diagonal:\n", np.diag([10, 20, 30]))
print("Upper triangular:\n", np.triu(np.ones((4, 4), dtype=int)))
print("Lower triangular:\n", np.tril(np.ones((4, 4), dtype=int)))
print("Checkerboard:\n", np.indices((4, 4)).sum(axis=0) % 2)

# 8. Exploration tool
print("\n--- Array Exploration ---")

def explore_array(arr):
    print("="*50)
    print("ARRAY EXPLORATION")
    print("="*50)
    print(f"Shape: {arr.shape}")
    print(f"Dimensions: {arr.ndim}")
    print(f"Size: {arr.size}")
    print(f"dtype: {arr.dtype}")
    print(f"itemsize: {arr.itemsize} bytes")
    print(f"nbytes: {arr.nbytes} bytes ({arr.nbytes/1024:.2f} KB)")
    print(f"strides: {arr.strides}")
    print(f"C contiguous: {arr.flags.c_contiguous}")
    print(f"F contiguous: {arr.flags.f_contiguous}")
    print(f"min: {arr.min():.4f}")
    print(f"max: {arr.max():.4f}")
    print(f"mean: {arr.mean():.4f}")

sample = np.random.randn(4, 6, 3)
explore_array(sample)

print("\nModule 2 complete!")
