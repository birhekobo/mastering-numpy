#import "../macros.typ": code-block

== Random Module Overview
NumPy's `np.random` provides fast, vectorized random number generation.

== Legacy vs New API
- *Legacy*: `np.random.rand()`, `np.random.seed()` (global state)
- *New (preferred)*: `np.random.default_rng()` (local Generator)

```python
rng = np.random.default_rng(seed=42)
rng.random((3, 3))       # uniform [0, 1)
rng.normal(0, 1, 100)    # normal distribution
rng.integers(0, 10, 20)  # random integers
```

== Distribution Functions
```python
np.random.uniform(low, high, size)    # uniform
np.random.normal(mean, std, size)     # normal
np.random.binomial(n, p, size)        # binomial
np.random.poisson(lam, size)          # poisson
np.random.exponential(scale, size)    # exponential
np.random.gamma(shape, scale, size)   # gamma
```

== Random Sampling
```python
np.random.choice(items, size=100, p=probs)  # weighted sampling
np.random.shuffle(arr)                       # in-place shuffle
np.random.permutation(arr)                   # shuffled copy
```

== Monte Carlo Simulation
```python
# Estimate pi
x = np.random.uniform(-1, 1, 100_000)
y = np.random.uniform(-1, 1, 100_000)
pi_est = 4 * np.mean(x**2 + y**2 <= 1)
```

== Seeding for Reproducibility
```python
np.random.seed(42)            # legacy
rng = np.random.default_rng(42)  # new API
```
