"""
Module 10: Performance Optimization
Performance: vectorization, broadcasting, memory, timing, benchmarks
"""
import numpy as np
import time

print("="*60)
print("MODULE 10: PERFORMANCE OPTIMIZATION")
print("="*60)

# 1. Vectorization vs loops
print("\n--- Vectorization vs Loops ---")

def euclidean_loops(X):
    n = X.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            diff = X[i] - X[j]
            D[i, j] = np.sqrt(np.dot(diff, diff))
    return D

def euclidean_vectorized(X):
    norm_sq = np.sum(X ** 2, axis=1)
    D_sq = norm_sq[:, np.newaxis] + norm_sq[np.newaxis, :] - 2 * X @ X.T
    np.maximum(D_sq, 0, out=D_sq)
    return np.sqrt(D_sq)

rng = np.random.default_rng(42)
X_small = rng.standard_normal((100, 20))

start = time.perf_counter()
D_loop = euclidean_loops(X_small)
loop_time = time.perf_counter() - start
print(f"Loops: {loop_time:.4f}s")

start = time.perf_counter()
D_vec = euclidean_vectorized(X_small)
vec_time = time.perf_counter() - start
print(f"Vectorized: {vec_time:.4f}s")
print(f"Speedup: {loop_time / vec_time:.1f}x")
print(f"Results match: {np.allclose(D_loop, D_vec)}")

# 2. Broadcasting examples
print("\n--- Broadcasting ---")
arr = np.random.randn(100, 10)
centered = arr - arr.mean(axis=0)
standardized = (arr - arr.mean(axis=0)) / arr.std(axis=0)
print(f"Centered shape: {centered.shape}")
print(f"Standardized shape: {standardized.shape}")

# Outer sum
x = np.array([1, 2, 3])
y = np.array([4, 5, 6, 7])
outer_sum = x[:, np.newaxis] + y[np.newaxis, :]
print("Outer sum:\n", outer_sum)

# Pairwise distance
points = np.array([[1, 2], [3, 4], [5, 6]])
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
distances = np.sqrt(np.sum(diff ** 2, axis=-1))
print("Pairwise distances:\n", distances)

# 3. Memory optimization
print("\n--- Memory Optimization ---")
shapes = [(1000, 1000), (5000, 5000)]
dtypes = [np.float16, np.float32, np.float64]
for shape in shapes:
    print(f"\nShape: {shape}")
    for dtype in dtypes:
        arr = np.ones(shape, dtype=dtype)
        print(f"  {str(dtype):10s}: {arr.nbytes / 1e6:.2f} MB")

# 4. In-place operations
print("\n--- In-Place Operations ---")
n = 10_000_000
arr = np.random.randn(n)

start = time.perf_counter()
b = arr + 1
t_alloc = time.perf_counter() - start
print(f"Allocating copy: {t_alloc:.4f}s")

start = time.perf_counter()
arr += 1
t_inplace = time.perf_counter() - start
print(f"In-place: {t_inplace:.4f}s")
print(f"Speedup: {t_alloc / t_inplace:.1f}x")

# 5. out parameter
print("\n--- Out Parameter ---")
a = np.random.randn(1000)
b = np.random.randn(1000)
result = np.empty_like(a)

start = time.perf_counter()
for _ in range(1000):
    c = np.add(a, b)
t_no_out = time.perf_counter() - start

start = time.perf_counter()
for _ in range(1000):
    np.add(a, b, out=result)
t_with_out = time.perf_counter() - start
print(f"Without out: {t_no_out:.4f}s, With out: {t_with_out:.4f}s")

# 6. Efficient array creation
print("\n--- Efficient Array Building ---")

def build_array_slow(n_chunks=500, chunk_size=100):
    result = np.empty((0, 10))
    for i in range(n_chunks):
        chunk = np.random.randn(chunk_size, 10)
        result = np.concatenate([result, chunk])
    return result

def build_array_fast(n_chunks=500, chunk_size=100):
    result = np.empty((n_chunks * chunk_size, 10))
    for i in range(n_chunks):
        result[i * chunk_size:(i + 1) * chunk_size] = np.random.randn(chunk_size, 10)
    return result

def build_array_fastest(n_chunks=500, chunk_size=100):
    return np.random.randn(n_chunks * chunk_size, 10)

start = time.perf_counter()
_ = build_array_fast(200, 100)
t_fast = time.perf_counter() - start
print(f"Pre-allocate: {t_fast:.4f}s")

start = time.perf_counter()
_ = build_array_fastest(200, 100)
t_fastest = time.perf_counter() - start
print(f"All at once: {t_fastest:.4f}s")

# 7. Timing benchmarks
print("\n--- Benchmarks ---")

def benchmark(func, *args, n_runs=5, label=None):
    for _ in range(3):
        func(*args)
    times = []
    for _ in range(n_runs):
        tic = time.perf_counter()
        func(*args)
        toc = time.perf_counter()
        times.append(toc - tic)
    times = np.array(times)
    label = label or func.__name__
    print(f"{label:30s}: {times.mean()*1000:8.3f} ms +/- {times.std()*1000:.3f} ms")

a = np.random.randn(2000, 2000)
b = np.random.randn(2000, 2000)

benchmark(lambda: a @ b, label="matmul (float64)")
benchmark(lambda: a.astype(np.float32) @ b.astype(np.float32), label="matmul (float32)")

# 8. NumPy vs Python benchmark
print("\n--- NumPy vs Python ---")
n = 5_000_000
py_list = list(range(n))
np_arr = np.arange(n, dtype=np.int64)

start = time.perf_counter()
total_py = sum(py_list)
print(f"Python sum: {time.perf_counter() - start:.4f}s")

start = time.perf_counter()
total_np = np.sum(np_arr)
print(f"NumPy sum: {time.perf_counter() - start:.4f}s")

# 9. Memory profiling
print("\n--- Memory Tracking ---")
arr = np.random.randn(5000, 5000)
print(f"Array nbytes: {arr.nbytes / 1e6:.2f} MB")

view = arr[:2500, :2500]
print(f"View nbytes: {view.nbytes / 1e6:.2f} MB")
print(f"View shares memory: {np.shares_memory(arr, view)}")

copy = arr[:2500, :2500].copy()
print(f"Copy nbytes: {copy.nbytes / 1e6:.2f} MB")

print("\nModule 10 complete!")
