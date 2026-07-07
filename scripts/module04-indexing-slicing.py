"""
Module 4: Array Indexing and Slicing
Indexing: basic, advanced, boolean, fancy, slicing, copy vs view, image pixels
"""
import numpy as np

print("="*60)
print("MODULE 4: INDEXING AND SLICING")
print("="*60)

# 1. Basic indexing
print("\n--- Basic Indexing ---")
arr = np.array([10, 20, 30, 40, 50])
print("arr:", arr)
print("arr[0]:", arr[0], "arr[2]:", arr[2], "arr[-1]:", arr[-1])

matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("matrix[1,2]:", matrix[1, 2])
print("Row 0:", matrix[0, :])
print("Col 2:", matrix[:, 2])

# 2. Slicing
print("\n--- Slicing ---")
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
print("arr[2:7]:", arr[2:7])
print("arr[1:9:2]:", arr[1:9:2])
print("arr[:5]:", arr[:5])
print("arr[::2]:", arr[::2])
print("arr[::-1]:", arr[::-1])

print("matrix[0:2, 1:3]:\n", matrix[0:2, 1:3])
print("matrix[::2, :]:\n", matrix[::2, :])
print("matrix[:, ::-1]:\n", matrix[:, ::-1])

# 3. Slice assignment
print("\n--- Slice Assignment ---")
m = np.zeros((4, 4))
m[0, :] = 1
m[:, 1] = 2
m[2:, 2:] = 9
m[range(4), range(4)] = 5
print("After slice assignment:\n", m)

# 4. Fancy indexing
print("\n--- Fancy Indexing ---")
arr = np.array([10, 20, 30, 40, 50, 60, 70, 80])
print("arr[[0,2,5]]:", arr[[0, 2, 5]])

matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("matrix[[0,2], :]:\n", matrix[[0, 2], :])
print("matrix[:, [1,3]]:\n", matrix[:, [1, 3]])
print("matrix[[0,1,2], [0,2,3]]:", matrix[[0, 1, 2], [0, 2, 3]])

# Cartesian product with ix_
rows = [0, 2]; cols = [0, 1]
print("ix_ product:\n", matrix[np.ix_(rows, cols)])

# 5. Boolean indexing
print("\n--- Boolean Indexing ---")
arr = np.array([10, 25, 3, 47, 8, 19, 30])
mask = arr > 20
print("arr > 20 mask:", mask)
print("arr[mask]:", arr[mask])
print("arr[arr > 20]:", arr[arr > 20])

print("(arr > 10) & (arr < 30):", arr[(arr > 10) & (arr < 30)])
print("(arr < 5) | (arr > 40):", arr[(arr < 5) | (arr > 40)])

# Boolean assignment (ReLU)
values = np.array([1, -2, 3, -4, 5]).reshape(1, 5)
values[values < 0] = 0
print("ReLU:", values)

# 6. np.where
print("\n--- np.where ---")
arr = np.array([1, -2, 3, -4, 5, -6])
result = np.where(arr < 0, 0, arr)
print("Replace negatives with 0:", result)

# 7. Copy vs View
print("\n--- Copy vs View ---")

def is_view(original, derived):
    return np.shares_memory(original, derived)

arr = np.array([1, 2, 3, 4, 5, 6])
view_slice = arr[0:3]
fancy_idx = arr[[0, 1, 2]]
bool_idx = arr[arr > 2]
print("Slice is view:", is_view(arr, view_slice))
print("Fancy is view:", is_view(arr, fancy_idx))
print("Boolean is view:", is_view(arr, bool_idx))

# Modifying view affects original
view_slice[0] = 99
print("Original after view modification:", arr)

# 8. Image pixel extraction (simulated)
print("\n--- Image Pixel Extraction ---")
image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
cx, cy = 50, 50
print("Center pixel (RGB):", image[cx, cy, :])
patch = image[0:10, 0:10, :]
print("Top-left 10x10 patch shape:", patch.shape)
thumbnail = image[::5, ::5, :]
print("Thumbnail shape (every 5th pixel):", thumbnail.shape)

# Color channels
red = image[:, :, 0]
green = image[:, :, 1]
blue = image[:, :, 2]
print("Channel shapes - R:", red.shape, "G:", green.shape, "B:", blue.shape)

# Brightness mask
brightness = image.mean(axis=2)
bright_mask = brightness > 200
print("Bright pixels (>200):", bright_mask.sum())

# 9. Raster subset example
print("\n--- Raster Subset ---")
elevation = np.random.uniform(0, 5000, (1000, 1000))
subset = elevation[300:500, 200:400]
print("Subset shape:", subset.shape)
print("Subset min:", subset.min(), "max:", subset.max())

# Zonal statistics
landcover = np.random.choice([0, 1, 2, 3], size=(1000, 1000))
ndvi = np.random.uniform(-0.5, 1.0, (1000, 1000))
for label, name in [(0, 'Water'), (1, 'Forest'), (2, 'Urban'), (3, 'Cropland')]:
    mask = landcover == label
    mean_ndvi = ndvi[mask].mean()
    print(f"{name:8s}: mean NDVI = {mean_ndvi:.3f}")

print("\nModule 4 complete!")
