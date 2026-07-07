"""
Module 9: Array Manipulation
Manipulation: reshape, flatten, transpose, concatenate, stack, split, resize
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

print("="*60)
print("MODULE 9: ARRAY MANIPULATION")
print("="*60)

# 1. Reshape and resize
print("\n--- Reshape and Resize ---")
arr = np.arange(12)
print("Original:", arr)
print("Reshape (3,4):\n", arr.reshape(3, 4))
print("Reshape (2,2,3):\n", arr.reshape(2, 2, 3))
print("Reshape (2,-1):\n", arr.reshape(2, -1))

# View vs Copy in reshape
reshaped_view = arr.reshape(3, 4)
reshaped_view[0, 0] = 999
print("Original after reshape view modification:", arr[0])
arr[0] = 0  # reset

# np.resize (repeats/truncates)
resized = np.resize(arr, (3, 4))
print("np.resize (3,4):\n", resized)
resized_small = np.resize(arr, (2,))
print("np.resize (2,):", resized_small)

# 2. Flatten and ravel
print("\n--- Flatten and Ravel ---")
arr = np.arange(12).reshape(3, 4)
print("ravel:", arr.ravel())
print("flatten:", arr.flatten())
print("ravel is view:", np.shares_memory(arr, arr.ravel()))
# For non-contiguous, ravel may copy
arr_f = np.arange(12).reshape(3, 4, order='F')
print("Fortran ravel shares:", np.shares_memory(arr_f, arr_f.ravel()))

# 3. Transpose
print("\n--- Transpose ---")
matrix = np.array([[1, 2, 3], [4, 5, 6]])
print("Original shape:", matrix.shape)
print("T shape:", matrix.T.shape)
print("T:\n", matrix.T)

arr_3d = np.arange(24).reshape(2, 3, 4)
print("3D original shape:", arr_3d.shape)
print("Full transpose:", arr_3d.transpose().shape)
print("Transpose (1,2,0):", arr_3d.transpose(1, 2, 0).shape)
print("swapaxes(0,2):", arr_3d.swapaxes(0, 2).shape)

# 4. Concatenation
print("\n--- Concatenation ---")
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
print("vstack:\n", np.vstack([a, b]))
print("hstack:\n", np.hstack([a, b]))

# 5. Stacking
print("\n--- Stacking ---")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("stack axis=0:\n", np.stack([a, b], axis=0))
print("stack axis=1:\n", np.stack([a, b], axis=1))
print("column_stack:\n", np.column_stack([a, b]))
print("row_stack:\n", np.row_stack([a, b]))

# 6. Splitting
print("\n--- Splitting ---")
arr = np.arange(16).reshape(4, 4)
print("Original:\n", arr)
parts = np.split(arr, 2, axis=0)
print("Split axis=0 into 2:")
for i, p in enumerate(parts):
    print(f"  Part {i}:\n{p}")

parts = np.split(arr, [1, 3], axis=1)
print("Split axis=1 at [1,3]:")
for i, p in enumerate(parts):
    print(f"  Part {i}:\n{p}")

print("hsplit:", [p.shape for p in np.hsplit(arr, 2)])
print("vsplit:", [p.shape for p in np.vsplit(arr, 2)])

# 7. Append, insert, delete
print("\n--- Append / Insert / Delete ---")
arr = np.array([1, 2, 3, 4, 5])
print("append:", np.append(arr, [6, 7, 8]))
print("insert at 2:", np.insert(arr, 2, 99))
print("delete index 2:", np.delete(arr, 2))
print("delete [0,2,4]:", np.delete(arr, [0, 2, 4]))

# 8. Sorting
print("\n--- Sorting ---")
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
print("Original:", arr)
print("Sorted:", np.sort(arr))

arr_2d = np.array([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
print("Sort axis=0:\n", np.sort(arr_2d, axis=0))
print("Sort axis=1:\n", np.sort(arr_2d, axis=1))

# argsort
names = np.array(['Charlie', 'Alice', 'Bob', 'David'])
ages = np.array([30, 25, 35, 28])
age_order = np.argsort(ages)
print("Names sorted by age:", names[age_order])

# lexsort
last_names = np.array(['Smith', 'Jones', 'Smith', 'Brown'])
first_names = np.array(['John', 'Alice', 'Bob', 'Charlie'])
indices = np.lexsort((first_names, last_names))
print("Lexsort:")
for i in indices:
    print(f"  {last_names[i]}, {first_names[i]}")

# 9. Unique and set operations
print("\n--- Unique and Sets ---")
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5])
unique_vals, counts = np.unique(arr, return_counts=True)
for v, c in zip(unique_vals, counts):
    print(f"  {v}: {c}")

a = np.array([1, 2, 3, 4, 5, 6])
b = np.array([4, 5, 6, 7, 8, 9])
print("Union:", np.union1d(a, b))
print("Intersection:", np.intersect1d(a, b))
print("Set diff (a-b):", np.setdiff1d(a, b))
print("In1d:", np.in1d(a, b))

# 10. Sliding window view
print("\n--- Sliding Window View ---")
timeseries = np.array([10, 12, 15, 14, 13, 16, 18, 20, 19, 17])
windows = sliding_window_view(timeseries, window_shape=3)
print("Windows (3-step):\n", windows)
print("Rolling mean:", windows.mean(axis=1))
print("Rolling max:", windows.max(axis=1))

# 2D sliding windows
image = np.arange(25).reshape(5, 5)
print("Image:\n", image)
patches = sliding_window_view(image, window_shape=(3, 3))
print("Patches shape:", patches.shape)
print("First 3x3 patch:\n", patches[0, 0])

print("\nModule 9 complete!")
