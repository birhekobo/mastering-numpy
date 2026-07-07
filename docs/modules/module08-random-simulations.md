---
title: "Module 8: Random Numbers and Simulation"
---

# Module 8: Random Numbers and Simulation

## Learning Objectives

- [ ] Use modern NumPy random generators with `default_rng`
- [ ] Understand seeds, `SeedSequence`, and reproducibility best practices
- [ ] Generate samples from uniform, normal, Poisson, and binomial distributions
- [ ] Implement Monte Carlo simulations for $\pi$ estimation and numerical integration
- [ ] Perform random sampling with `choice`, `shuffle`, and `permutation`
- [ ] Build a dice rolling simulation and analyze outcomes
- [ ] Create a weather simulation using stochastic processes
- [ ] Conduct basic risk analysis with Monte Carlo methods

---

## Introduction to NumPy Random

Random number generation is central to simulation, sampling, bootstrapping, and stochastic modeling. NumPy provides two approaches:

1. **Legacy API** (`np.random.seed`, `np.random.rand`, etc.) — simpler but less flexible
2. **Modern API** (`np.random.default_rng`, `Generator`) — recommended for all new code

```{admonition} note
:class: note
The modern `Generator` API (introduced in NumPy 1.17) uses the **PCG-64** algorithm by default, which has better statistical properties than the legacy Mersenne Twister (`MT19937`). It also provides a cleaner interface and better reproducibility features.
```

```python
import numpy as np

# Modern API (preferred)
rng = np.random.default_rng(42)

# Legacy API (still works, not recommended for new code)
np.random.seed(42)
```

---

## Random Generators

### `default_rng` — The Modern Way

`np.random.default_rng(seed=None)` creates a `Generator` object with PCG-64 as the default bit generator:

```python
# Without seed — truly random (system entropy)
rng = np.random.default_rng()

# With seed — deterministic, reproducible
rng = np.random.default_rng(2024)

# Generate random values
print(rng.random())        # Uniform [0, 1) scalar
print(rng.random((3, 4)))  # 3×4 array
```

```{tab} Modern Generator API
```python
rng = np.random.default_rng(42)
samples = rng.normal(loc=0, scale=1, size=1000)
```
```

```{tab} Legacy API
```python
np.random.seed(42)
samples = np.random.normal(loc=0, scale=1, size=1000)
```
```

### Available Bit Generators

| Generator | Algorithm | Period | Speed | Statistical Quality |
|---|---|---|---|---|
| `PCG64` (default) | PCG-64 | $2^{128}$ | Fast | Excellent |
| `MT19937` | Mersenne Twister | $2^{19937}$ | Moderate | Good (legacy) |
| `Philox` | Philox-4x64 | $2^{256}$ | Moderate | Excellent (parallel) |
| `SFC64` | SFC64 | $2^{64}$ | Very fast | Good |

```python
# Using a specific bit generator
from numpy.random import PCG64, MT19937, Philox

# For parallel computing (independent streams)
rng_parallel = np.random.default_rng(Philox(42))

# For legacy compatibility
rng_legacy = np.random.default_rng(MT19937(42))
```

---

## Seeds and Reproducibility

### Why Seeds Matter

A seed initializes the random number generator to a known state, ensuring **reproducibility** — the same seed always produces the same sequence:

```python
def simulate_experiment(seed):
    """Reproducible simulation."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, 10)
    return data.mean()

# Same seed → same result
print(simulate_experiment(42))  # -0.234...
print(simulate_experiment(42))  # -0.234... (identical)
```

```{admonition} warning
:class: warning
Never use the same seed for different parts of a simulation! If two processes use the same seed, they'll generate identical "random" numbers, potentially creating spurious correlations. Use `SeedSequence` to generate independent seeds.
```

### `SeedSequence` — Hierarchical Seeding

`SeedSequence` provides a robust way to generate independent seeds for parallel or nested simulations:

```python
from numpy.random import SeedSequence

ss = SeedSequence(12345)  # master seed

# Generate independent sub-seeds
child_seeds = ss.spawn(5)  # 5 independent seeds

# Each child produces different random numbers
generators = [np.random.default_rng(s) for s in child_seeds]
for i, g in enumerate(generators):
    print(f"Generator {i}: {g.random():.4f}")

# Nested spawning for hierarchical simulations
grandchildren = child_seeds[0].spawn(3)
for i, g in enumerate([np.random.default_rng(s) for s in grandchildren]):
    print(f"Grandchild {i}: {g.random():.4f}")
```

```{admonition} tip
:class: tip
Follow this reproducibility pattern: set a single master seed at the top of your script, then use `SeedSequence.spawn(N)` to create independent seeds for parallel workers, different experiments, or different stages of your simulation.
```

---

## Uniform Distribution

### `uniform` — Continuous Uniform

The uniform distribution on $[a, b]$ has PDF:

$$
f(x) = \frac{1}{b - a}, \quad a \leq x \leq b
$$

```python
rng = np.random.default_rng(42)

# Uniform [0, 1)
u = rng.uniform(low=0.0, high=1.0, size=1000)
print(f"Mean: {u.mean():.4f} (expected: 0.5)")
print(f"Std:  {u.std():.4f} (expected: {1 / np.sqrt(12):.4f})")

# Uniform [10, 20)
u_scaled = rng.uniform(low=10, high=20, size=(100, 100))
```

### `rand` — Legacy Uniform

```python
# Legacy equivalent — uniform [0, 1)
sample = np.random.rand(3, 4)  # 3×4 array
```

---

## Normal/Gaussian Distribution

### `normal` — The Bell Curve

The normal distribution with mean $\mu$ and standard deviation $\sigma$:

$$
f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

```python
# Standard normal: μ=0, σ=1
standard_normal = rng.normal(loc=0.0, scale=1.0, size=10000)
print(f"Mean: {standard_normal.mean():.4f}")
print(f"Std:  {standard_normal.std():.4f}")

# Custom normal
height_samples = rng.normal(loc=170, scale=10, size=1000)  # human heights (cm)

# Empirical rule check
mean, std = height_samples.mean(), height_samples.std()
within_1 = np.mean(np.abs(height_samples - mean) < std)
within_2 = np.mean(np.abs(height_samples - mean) < 2 * std)
within_3 = np.mean(np.abs(height_samples - mean) < 3 * std)
print(f"Within 1σ: {within_1:.1%} (68%)")
print(f"Within 2σ: {within_2:.1%} (95%)")
print(f"Within 3σ: {within_3:.1%} (99.7%)")
```

### `randn` — Legacy Standard Normal

```python
# Equivalent to rng.normal(0, 1, size)
legacy = np.random.randn(1000)
```

```{admonition} note
:class: note
The **Central Limit Theorem** states that the sum (or mean) of many independent random variables approaches a normal distribution, regardless of the original distribution. This is why the normal distribution appears everywhere in nature and simulation.
```

### Generating Multivariate Normal

```python
# Correlated random variables
mean = [0, 0]
cov = [[1, 0.8],
       [0.8, 1]]

multivariate = rng.multivariate_normal(mean, cov, size=1000)
print(f"Shape: {multivariate.shape}")  # (1000, 2)
print(f"Correlation: {np.corrcoef(multivariate.T)[0, 1]:.4f}")
```

---

## Poisson Distribution

The Poisson distribution models the number of events occurring in a fixed interval:

$$
P(k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \ldots
$$

where $\lambda$ is the average rate.

```python
# Number of customer arrivals per hour (avg rate λ=5)
arrivals = rng.poisson(lam=5, size=1000)
print(f"Mean arrivals: {arrivals.mean():.2f} (λ=5)")
print(f"Variance: {arrivals.var():.2f} (λ=5)")

# Zero-inflated? Check probability of no arrivals
p_zero = np.mean(arrivals == 0)
print(f"P(no arrivals): {p_zero:.4f} (expected: {np.exp(-5):.4f})")

# Simulating over time
hourly_arrivals = rng.poisson(lam=5, size=(24, 7))  # 24 hours × 7 days
print(f"Daily total arrrivals: {hourly_arrivals.sum(axis=0)}")
```

```{admonition} tip
:class: tip
Use Poisson for: website traffic per hour, radioactive decay counts, customer arrivals, insurance claims per period, or any count data where events are independent.
```

---

## Binomial Distribution

The binomial distribution models the number of successes in $n$ independent Bernoulli trials, each with probability $p$:

$$
P(k) = \binom{n}{k} p^k (1-p)^{n-k}
$$

```python
# Coin flips: 10 flips, fair coin (p=0.5)
coin_flips = rng.binomial(n=10, p=0.5, size=10000)

print(f"Mean heads: {coin_flips.mean():.2f} (expected: {10*0.5})")
print(f"Std: {coin_flips.std():.2f} (expected: {np.sqrt(10*0.5*0.5):.2f})")

# Probability of exactly 5 heads
p_5_heads = np.mean(coin_flips == 5)
print(f"P(exactly 5): {p_5_heads:.4f}")

# Quality control: 1% defect rate, sample of 100
defects = rng.binomial(n=100, p=0.01, size=10000)
print(f"Mean defects: {defects.mean():.2f}")
print(f"P(≥3 defects): {np.mean(defects >= 3):.4f}")

# Compare with normal approximation (valid when np ≥ 10)
mean = 100 * 0.05  # n=100, p=0.05
std = np.sqrt(100 * 0.05 * 0.95)
approx = rng.normal(mean, std, 10000)
```

```{tab} Single binomial
```python
# One experiment
result = rng.binomial(n=10, p=0.5)
```
```

```{tab} Multiple experiments
```python
# 1000 experiments at once
results = rng.binomial(n=10, p=0.5, size=1000)
```
```

---

## Monte Carlo Simulation

Monte Carlo methods use repeated random sampling to solve problems that might be deterministic in principle. The name comes from the Monte Carlo Casino in Monaco, coined by physicists working on the Manhattan Project.

### Estimating $\pi$

The classic example: randomly sample points in a unit square and count how many fall inside the unit circle.

$$
\frac{\text{points in circle}}{\text{total points}} \approx \frac{\pi/4}{1} \quad \Rightarrow \quad \pi \approx 4 \times \frac{\text{hits}}{\text{total}}
$$

```python
def estimate_pi(n_points, seed=42):
    """Estimate π using Monte Carlo."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n_points)
    y = rng.uniform(-1, 1, n_points)

    inside = x**2 + y**2 <= 1
    pi_estimate = 4 * np.sum(inside) / n_points

    return pi_estimate, np.abs(pi_estimate - np.pi)

# Test with increasing samples
for n in [100, 1000, 10_000, 100_000, 1_000_000]:
    pi_est, error = estimate_pi(n)
    print(f"n={n:7,d}: π ≈ {pi_est:.6f}, error = {error:.6f}")
```

```{admonition} note
:class: note
The error of Monte Carlo estimation scales as $O(1/\sqrt{n})$ — to halve the error, you need **4×** more samples. This is slow convergence, but the method is independent of dimensionality, making it ideal for high-dimensional integrals where grid-based methods fail.
```

### Monte Carlo Integration

Estimate $\int_a^b f(x) \, dx$ by sampling:

$$
\int_a^b f(x) \, dx \approx (b - a) \cdot \frac{1}{n} \sum_{i=1}^{n} f(x_i), \quad x_i \sim U[a, b]
$$

```python
def monte_carlo_integrate(f, a, b, n_samples=100000, seed=42):
    """Estimate ∫_a^b f(x) dx using Monte Carlo."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(a, b, n_samples)
    fx = f(x)
    integral = (b - a) * np.mean(fx)
    std_error = (b - a) * np.std(fx) / np.sqrt(n_samples)
    return integral, std_error

# ∫_0^π sin(x) dx = 2
f = np.sin
result, error = monte_carlo_integrate(f, 0, np.pi)
print(f"∫sin(x)dx ≈ {result:.6f} (true: 2.0)")
print(f"Standard error: ±{error:.6f}")

# ∫_0^1 x² dx = 1/3
f = lambda x: x**2
result, error = monte_carlo_integrate(f, 0, 1)
print(f"∫x²dx ≈ {result:.6f} (true: {1/3:.6f})")
```

### Convergence Visualization

```python
def convergence_study(n_max=100000, step=1000):
    """Show how Monte Carlo error decreases with n."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, n_max)
    y = rng.uniform(-1, 1, n_max)
    inside = x**2 + y**2 <= 1

    ns = np.arange(step, n_max + 1, step)
    pi_estimates = 4 * np.cumsum(inside)[ns - 1] / ns
    errors = np.abs(pi_estimates - np.pi)

    print(f"n={ns[0]:,d}: error={errors[0]:.6f}")
    print(f"n={ns[-1]:,d}: error={errors[-1]:.6f}")

convergence_study()
```

---

## Random Sampling

### `choice` — Weighted and Unweighted Sampling

```python
# Simple random sample (without replacement)
population = np.arange(100)
sample = rng.choice(population, size=10, replace=False)
print(f"Sample (no replacement): {sample}")

# With replacement (bootstrapping)
bootstrap_sample = rng.choice(population, size=100, replace=True)
print(f"Bootstrap (with repl.): {bootstrap_sample}")

# Weighted sampling
colors = np.array(['red', 'green', 'blue', 'yellow'])
weights = np.array([0.5, 0.25, 0.15, 0.10])
draws = rng.choice(colors, size=1000, p=weights)
for color in colors:
    print(f"{color}: {np.mean(draws == color):.2%} (expected {dict(zip(colors, weights))[color]:.0%})")
```

### `shuffle` — In-Place Permutation

```python
# In-place shuffling (modifies original array)
deck = np.arange(52)
rng.shuffle(deck)
print(f"Shuffled deck (first 10): {deck[:10]}")

# For multi-dimensional arrays, only first axis is shuffled
matrix = np.arange(12).reshape(4, 3)
print(f"Before shuffle:\n{matrix}")
rng.shuffle(matrix)
print(f"After shuffle (rows permuted):\n{matrix}")
```

### `permutation` — Returns a New Array

```python
# Returns a shuffled copy (doesn't modify original)
arr = np.arange(10)
permuted = rng.permutation(arr)
print(f"Original: {arr}")
print(f"Permuted: {permuted}")

# Also accepts an integer: rng.permutation(10)
permuted_n = rng.permutation(10)
print(f"Permuted (int): {permuted_n}")
```

```{admonition} warning
:class: warning
`rng.shuffle` modifies the array **in place** and returns `None`. `rng.permutation` returns a **new array** and leaves the original unchanged. Confusing the two is a common bug!
```

---

## Projects

### Project 1: Dice Rolling Simulation

```python
class DiceSimulator:
    """Simulate rolling dice of various configurations."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.history = {}

    def roll(self, n_dice=1, sides=6, n_trials=1):
        """Roll dice and return results."""
        rolls = self.rng.integers(1, sides + 1, size=(n_trials, n_dice))
        sums = rolls.sum(axis=1)
        return {
            'rolls': rolls,
            'sums': sums,
            'mean': sums.mean(),
            'std': sums.std(),
        }

    def probability_of_sum(self, target_sum, n_dice=2, sides=6, n_trials=100000):
        """Estimate probability of a specific sum."""
        results = self.roll(n_dice, sides, n_trials)
        prob = np.mean(results['sums'] == target_sum)
        return prob

    def analyze_distribution(self, n_dice=2, sides=6, n_trials=100000):
        """Full distribution analysis."""
        results = self.roll(n_dice, sides, n_trials)
        sums = results['sums']

        unique, counts = np.unique(sums, return_counts=True)
        probs = counts / n_trials

        print(f"Distribution for {n_dice}d{sides}:")
        for s, p in zip(unique, probs):
            bar = '█' * int(p * 200)
            print(f"Sum {s:2d}: {p:.4f} {bar}")
        print(f"\nExpected: {results['mean']:.2f}")
        print(f"Theoretical: {n_dice * (sides + 1) / 2:.2f}")
        return unique, probs

# Run simulation
dice = DiceSimulator(42)
dice.analyze_distribution(n_dice=2, sides=6, n_trials=100000)
```

### Project 2: Weather Simulation

```python
class WeatherSimulator:
    """Stochastic weather simulation."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def simulate_temperature(self, n_days, base_temp=15, amplitude=10, noise=5):
        """Simulate daily temperatures with seasonal pattern."""
        days = np.arange(n_days)
        seasonal = base_temp + amplitude * np.sin(2 * np.pi * days / 365 - np.pi/2)
        daily_noise = self.rng.normal(0, noise, n_days)
        return seasonal + daily_noise

    def simulate_rainfall(self, n_days, wet_season=True):
        """Simulate daily rainfall using Markov chain."""
        rainy = np.zeros(n_days, dtype=bool)

        # Transition probabilities
        if wet_season:
            p_rain_given_rain = 0.6
            p_rain_given_dry = 0.3
        else:
            p_rain_given_rain = 0.3
            p_rain_given_dry = 0.1

        # First day
        rainy[0] = self.rng.random() < p_rain_given_dry

        for i in range(1, n_days):
            if rainy[i - 1]:
                rainy[i] = self.rng.random() < p_rain_given_rain
            else:
                rainy[i] = self.rng.random() < p_rain_given_dry

        # Rainfall amounts (exponential)
        amounts = np.zeros(n_days)
        amounts[rainy] = self.rng.exponential(scale=10, size=rainy.sum())

        return {'rainy': rainy, 'amounts': amounts,
                'rain_days': rainy.sum(), 'total_rain': amounts.sum()}

    def full_weather(self, n_years=1):
        """Simulate n_years of daily weather."""
        n_days = n_years * 365
        temps = self.simulate_temperature(n_days)
        rainfall = self.simulate_rainfall(n_days)

        return {
            'temperature': temps,
            'rainfall': rainfall['amounts'],
            'rainy_days': rainfall['rainy'],
            'mean_temp': temps.mean(),
            'total_rain': rainfall['total_rain'],
        }

weather = WeatherSimulator(42)
result = weather.full_weather(n_years=5)
print(f"Mean temperature: {result['mean_temp']:.1f}°C")
print(f"Total rainfall: {result['total_rain']:.0f} mm")
print(f"Rainy days: {result['rainy_days'].sum()} out of {len(result['temperature'])}")
```

### Project 3: Risk Analysis

```python
def portfolio_risk_simulation(
    initial_investment=10000,
    mean_return=0.07,
    volatility=0.15,
    years=10,
    n_simulations=10000,
    seed=42
):
    """Monte Carlo simulation of portfolio value."""
    rng = np.random.default_rng(seed)
    n_days = years * 252  # trading days

    # Daily parameters
    daily_return = mean_return / 252
    daily_vol = volatility / np.sqrt(252)

    # Simulate all paths simultaneously
    returns = rng.normal(daily_return, daily_vol, (n_simulations, n_days))
    cumulative_returns = np.cumprod(1 + returns, axis=1)
    portfolio_values = initial_investment * cumulative_returns

    final_values = portfolio_values[:, -1]

    # Risk metrics
    var_95 = np.percentile(final_values, 5)  # Value at Risk (95%)
    cvar_95 = final_values[final_values <= var_95].mean()
    prob_loss = np.mean(final_values < initial_investment)

    print(f"Final portfolio statistics:")
    print(f"  Median: ${np.median(final_values):,.0f}")
    print(f"  Mean:   ${final_values.mean():,.0f}")
    print(f"  Std:    ${final_values.std():,.0f}")
    print(f"  VaR(95%): ${var_95:,.0f}")
    print(f"  CVaR(95%): ${cvar_95:,.0f}")
    print(f"  P(loss):   {prob_loss:.1%}")

    return portfolio_values

portfolio_risk_simulation(initial_investment=10000)
```

```{admonition} danger
:class: danger
Monte Carlo simulation for financial risk is a powerful tool, but it's only as good as its assumptions. Assuming normally distributed returns underestimates tail risk (black swan events). Real-world financial returns have **fat tails** — consider using Student's t-distribution or historical bootstrapping for more realistic simulations.
```

---

## Reproducibility Best Practices

### Checklist

1. **Always set a seed** at the start of your script or notebook
2. **Use `default_rng`** instead of the legacy `np.random` functions
3. **Use `SeedSequence.spawn()`** for parallel or nested simulations
4. **Never reuse seeds** across independent simulations
5. **Save the seed** with your results for traceability
6. **Document the seeding strategy** in your code comments

### Template for Reproducible Research

```python
import numpy as np
from numpy.random import SeedSequence
import hashlib
import json

class ReproducibleSimulation:
    """Simulation framework with full reproducibility."""

    def __init__(self, experiment_name="simulation"):
        self.experiment_name = experiment_name
        self.metadata = {}

    def run(self, config, master_seed=42):
        """Run simulation with full traceability."""
        # Set up seeding
        ss = SeedSequence(master_seed)
        rng = np.random.default_rng(ss)

        # Store metadata
        self.metadata = {
            'experiment': self.experiment_name,
            'master_seed': master_seed,
            'config': config,
            'bit_generator': str(type(rng.bit_generator)),
        }

        # Run simulation
        result = self._simulate(rng, config)

        # Generate data fingerprint
        result_bytes = result.tobytes()
        self.metadata['fingerprint'] = hashlib.sha256(result_bytes).hexdigest()[:16]

        return result, self.metadata

    def _simulate(self, rng, config):
        """Core simulation logic (override in subclass)."""
        return rng.normal(0, 1, config.get('n_samples', 1000))

# Usage
sim = ReproducibleSimulation("test")
data, meta = sim.run({'n_samples': 1000})
print(f"Metadata: {json.dumps(meta, indent=2)}")
```

```{admonition} tip
:class: tip
Always record the seed, NumPy version, and any parameters alongside your simulation results. Even better, use `SeedSequence` and store the `entropy` value so you can regenerate the exact sequence of seeds used.
```

---

## Common Mistakes

### Mistake 1: Reusing Seeds Across Simulation Stages

```python
# WRONG — both parts produce the same data!
np.random.seed(42)
part1 = np.random.randn(10)
np.random.seed(42)  # reset!
part2 = np.random.randn(10)

# RIGHT — use sequential generation
rng = np.random.default_rng(42)
part1 = rng.normal(0, 1, 10)
part2 = rng.normal(0, 1, 10)
```

### Mistake 2: Using Legacy and Modern APIs Together

```python
rng = np.random.default_rng(42)
a = rng.random(5)

# WRONG — advances a different internal state
b = np.random.rand(5)

# RIGHT — use the same generator for everything
c = rng.random(5)
```

### Mistake 3: Ignoring Replacement in Sampling

```python
population = np.arange(1000)

# WRONG — default is replace=True, may get duplicates
sample = rng.choice(population, size=100)

# RIGHT — explicit
sample = rng.choice(population, size=100, replace=False)
```

### Mistake 4: Forgetting that Shuffle is In-Place

```python
arr = np.arange(10)

# WRONG — shuffle returns None!
new_arr = rng.shuffle(arr)
print(type(new_arr))  # NoneType

# RIGHT — arr is modified in place
rng.shuffle(arr)
print(arr)
```

---

## Performance Tips

1. **Generate all samples at once.** Generating a large array in one call is much faster than looping:

```python
# FAST
all_samples = rng.normal(0, 1, 1000000)

# SLOW
samples = np.array([rng.normal(0, 1) for _ in range(1000000)])
```

2. **Use `size` parameter** instead of reshaping:

```python
# Both produce (100, 100) arrays but size is cleaner
rng.random((100, 100))  # good
rng.random(10000).reshape(100, 100)  # avoid
```

3. **Pre-allocate for cumulative simulations:**

```python
# Pre-allocate is faster than repeated concatenation
n = 1000000
results = np.zeros(n)
rng = np.random.default_rng(42)
for i in range(n):
    results[i] = rng.exponential()  # not np.append!
```

4. **Use `Generator.integers` instead of `np.floor(rng.random() * n)`:**

```python
# FAST and clean
dice = rng.integers(1, 7, size=1000)

# WORSE
dice_bad = np.floor(rng.random(1000) * 6 + 1).astype(int)
```

5. **Thread safety:** Generator objects are not thread-safe. Use separate generators (via `SeedSequence.spawn()`) for each thread.

---

## Review Questions

1. What is the difference between `np.random.seed(42)` and `np.random.default_rng(42)`?
2. Why is `SeedSequence` preferred over manually setting seeds for parallel simulations?
3. What does the Central Limit Theorem guarantee about the sum of random variables?
4. How would you use Monte Carlo to estimate the value of a definite integral?
5. Explain the difference between `shuffle` and `permutation`.
6. What is the relationship between the binomial and Poisson distributions?
7. Why does Monte Carlo error decrease as $O(1/\sqrt{n})$? How many more samples do you need to halve the error?

---

## Summary

In this module, you learned:

- **Modern random API**: `default_rng` with PCG-64, `Generator` objects
- **Seeding**: `SeedSequence` for hierarchical, reproducible, and independent random streams
- **Distributions**: uniform (`uniform`), normal (`normal`), Poisson (`poisson`), binomial (`binomial`), multivariate normal (`multivariate_normal`)
- **Monte Carlo methods**: $\pi$ estimation, numerical integration, convergence behavior
- **Random sampling**: `choice` (with/without weights), `shuffle` (in-place), `permutation` (copy)
- **Simulation projects**: dice rolling, Markov-chain weather, portfolio risk analysis
- **Best practices**: reproducible research, seed management, parallel simulation patterns

In the next module, we'll dive into array manipulation techniques — reshaping, stacking, splitting, and sorting.

---

## Practice Exercises

**Exercise 1:** Use Monte Carlo to estimate the volume of a 5-dimensional unit hypersphere. The true volume is $V_5 = \pi^{5/2} / \Gamma(5/2 + 1) \approx 5.26$. Generate 100,000 points in the 5D hypercube $[-1, 1]^5$ and compute the proportion inside the hypersphere.

**Exercise 2:** Simulate rolling three 6-sided dice 50,000 times. Compute the probability distribution of the sum. What is the most likely sum? What is the probability of rolling a sum of 10 or higher?

**Exercise 3:** Generate 10,000 samples from a Poisson distribution with λ = 3. Compute the sample mean and variance. Compare the observed frequencies with the theoretical Poisson PMF: $P(k) = e^{-3} 3^k / k!$.

**Exercise 4:** Implement a simple Markov chain weather model with 3 states: Sunny (0), Cloudy (1), Rainy (2). Define a 3×3 transition probability matrix and simulate 365 days of weather. Compute the stationary distribution (be careful — this requires eigen decomposition).

**Exercise 5:** A/B testing simulation: generate two groups of 1000 visitors each. Group A has a 5% conversion rate, Group B has a 6% conversion rate. Use `rng.binomial` to simulate conversions. Run 10,000 simulations and compute the probability that Group B outperforms Group A by at least 20%.

**Exercise 6:** Implement a bootstrap confidence interval for the median: given a sample of 50 values from an exponential distribution (λ=2), generate 10,000 bootstrap resamples and compute the 95% confidence interval for the median.
