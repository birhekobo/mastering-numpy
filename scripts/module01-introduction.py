"""
Module 1: Introduction to NumPy
Basic NumPy introduction: creating arrays, array properties, basic arithmetic, simple calculator
"""
import numpy as np
import time

print("=" * 60)
print("MODULE 1: INTRODUCTION TO NUMPY")
print("=" * 60)

# 1. Creating arrays from Python lists
print("\n--- Creating Arrays ---")
arr_1d = np.array([1, 2, 3, 4, 5])
print("1D array:", arr_1d)

arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
print("2D array:\n", arr_2d)

arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print("3D array shape:", arr_3d.shape)

# 2. Array properties
print("\n--- Array Properties ---")
arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("Array:\n", arr)
print("Shape:", arr.shape)
print("Dimensions:", arr.ndim)
print("Size:", arr.size)
print("Data type:", arr.dtype)
print("Item size:", arr.itemsize, "bytes")
print("Total bytes:", arr.nbytes, "bytes")

# 3. Memory efficiency demonstration
print("\n--- Memory Efficiency ---")
py_list = [0.0] * 1_000_000
list_size = __import__('sys').getsizeof(py_list)
total_py = list_size + 1_000_000 * __import__('sys').getsizeof(0.0)
print(f"Python list memory: ~{total_py / 1e6:.1f} MB")

np_arr = np.zeros(1_000_000, dtype=np.float64)
print(f"NumPy array memory: {np_arr.nbytes / 1e6:.1f} MB")

# 4. Speed benchmark
print("\n--- Speed Benchmark ---")
size = 10_000_000
py_list = list(range(size))
start = time.perf_counter()
py_result = [x ** 2 for x in py_list]
print(f"Python list: {time.perf_counter() - start:.4f} sec")

np_arr = np.arange(size, dtype=np.float64)
start = time.perf_counter()
np_result = np_arr ** 2
print(f"NumPy array: {time.perf_counter() - start:.4f} sec")

# 5. Basic arithmetic
print("\n--- Basic Arithmetic ---")
a = np.array([10, 20, 30, 40])
b = np.array([1, 2, 3, 4])
print("a + b =", a + b)
print("a - b =", a - b)
print("a * b =", a * b)
print("a / b =", a / b)
print("a ** 2 =", a ** 2)

# 6. ArrayCalculator mini-project
print("\n--- Array Calculator ---")

class ArrayCalculator:
    def __init__(self, name="NumPy Calculator"):
        self.name = name
        self.history = []

    def operate(self, a, b, operation):
        operations = {
            'add': np.add, 'subtract': np.subtract, 'multiply': np.multiply,
            'divide': np.divide, 'power': np.power, 'mod': np.mod,
        }
        result = operations[operation](a, b)
        self.history.append({
            'shape_a': np.shape(a), 'shape_b': np.shape(b),
            'operation': operation, 'result_shape': np.shape(result)
        })
        return result

    def show_history(self):
        if not self.history:
            print("No calculations yet.")
            return
        for i, entry in enumerate(self.history, 1):
            print(f"{i}. {entry['shape_a']} {entry['operation']} {entry['shape_b']} -> {entry['result_shape']}")

    def describe_array(self, arr):
        return {
            'shape': arr.shape, 'dimensions': arr.ndim, 'elements': arr.size,
            'dtype': arr.dtype, 'min': np.min(arr), 'max': np.max(arr),
            'mean': np.mean(arr), 'std': np.std(arr),
        }

calc = ArrayCalculator()
temperatures_c = np.array([15, 22, 30, 8, 12, 25, 19])
print("Temperatures (C):", temperatures_c)

fahrenheit = calc.operate(temperatures_c, 32, 'add')
fahrenheit = calc.operate(fahrenheit, 9/5, 'multiply')
print("Temperatures (F):", fahrenheit)

desc = calc.describe_array(temperatures_c)
print("Description:", desc)
calc.show_history()

print("\nModule 1 complete!")
