"""
Module 8: Random Numbers and Simulation
Random: generators, distributions, Monte Carlo, dice/weather simulation
"""
import numpy as np

print("="*60)
print("MODULE 8: RANDOM NUMBERS AND SIMULATION")
print("="*60)

# 1. Modern generator API
print("\n--- Random Generators ---")
rng = np.random.default_rng(42)
print("Uniform [0,1):", rng.random())
print("Uniform (3x4):\n", rng.random((3, 4)))
print("Normal (0,1):", rng.normal(0, 1, 5))

# 2. Distribution sampling
print("\n--- Distributions ---")
u = rng.uniform(low=0.0, high=1.0, size=10000)
print(f"Uniform mean: {u.mean():.4f} (expected: 0.5)")
print(f"Uniform std: {u.std():.4f} (expected: {1/np.sqrt(12):.4f})")

normal = rng.normal(loc=0.0, scale=1.0, size=10000)
print(f"Normal mean: {normal.mean():.4f}, std: {normal.std():.4f}")

poisson = rng.poisson(lam=5, size=1000)
print(f"Poisson mean: {poisson.mean():.2f} (expected: 5)")

binomial = rng.binomial(n=10, p=0.5, size=10000)
print(f"Binomial mean: {binomial.mean():.2f} (expected: 5)")

# Multivariate normal
mean = [0, 0]
cov = [[1, 0.8], [0.8, 1]]
multivar = rng.multivariate_normal(mean, cov, size=1000)
print(f"Multivariate corr: {np.corrcoef(multivar.T)[0,1]:.4f}")

# 3. Monte Carlo pi estimation
print("\n--- Monte Carlo Pi ---")

def estimate_pi(n_points, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n_points)
    y = rng.uniform(-1, 1, n_points)
    inside = x**2 + y**2 <= 1
    pi_est = 4 * np.sum(inside) / n_points
    return pi_est

for n in [100, 1000, 10000, 100000]:
    pi_est = estimate_pi(n)
    print(f"n={n:7,d}: pi ~ {pi_est:.6f}, error = {abs(pi_est - np.pi):.6f}")

# 4. Monte Carlo integration
print("\n--- Monte Carlo Integration ---")

def monte_carlo_integrate(f, a, b, n_samples=100000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(a, b, n_samples)
    fx = f(x)
    integral = (b - a) * np.mean(fx)
    return integral

result = monte_carlo_integrate(np.sin, 0, np.pi)
print(f"Integral of sin(x) from 0 to pi: {result:.6f} (true: 2.0)")

result = monte_carlo_integrate(lambda x: x**2, 0, 1)
print(f"Integral of x^2 from 0 to 1: {result:.6f} (true: {1/3:.6f})")

# 5. Dice simulation
print("\n--- Dice Rolling Simulation ---")

class DiceSimulator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def analyze_distribution(self, n_dice=2, sides=6, n_trials=100000):
        rolls = self.rng.integers(1, sides + 1, size=(n_trials, n_dice))
        sums = rolls.sum(axis=1)
        unique, counts = np.unique(sums, return_counts=True)
        probs = counts / n_trials
        print(f"Distribution for {n_dice}d{sides}:")
        for s, p in zip(unique, probs):
            bar = '#' * int(p * 200)
            print(f"Sum {s:2d}: {p:.4f} {bar}")
        print(f"Mean: {sums.mean():.2f}, Theoretical: {n_dice * (sides + 1) / 2:.2f}")
        return unique, probs

dice = DiceSimulator(42)
dice.analyze_distribution(n_dice=2, sides=6, n_trials=100000)

# 6. Weather simulation
print("\n--- Weather Simulation ---")

class WeatherSimulator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def simulate_temperature(self, n_days, base_temp=15, amplitude=10, noise=5):
        days = np.arange(n_days)
        seasonal = base_temp + amplitude * np.sin(2 * np.pi * days / 365 - np.pi/2)
        daily_noise = self.rng.normal(0, noise, n_days)
        return seasonal + daily_noise

    def simulate_rainfall(self, n_days, wet_season=True):
        if wet_season:
            p_rain_given_rain, p_rain_given_dry = 0.6, 0.3
        else:
            p_rain_given_rain, p_rain_given_dry = 0.3, 0.1
        rainy = np.zeros(n_days, dtype=bool)
        rainy[0] = self.rng.random() < p_rain_given_dry
        for i in range(1, n_days):
            if rainy[i-1]:
                rainy[i] = self.rng.random() < p_rain_given_rain
            else:
                rainy[i] = self.rng.random() < p_rain_given_dry
        amounts = np.zeros(n_days)
        amounts[rainy] = self.rng.exponential(scale=10, size=rainy.sum())
        return {'rainy': rainy, 'amounts': amounts,
                'rain_days': rainy.sum(), 'total_rain': amounts.sum()}

    def full_weather(self, n_years=1):
        n_days = n_years * 365
        temps = self.simulate_temperature(n_days)
        rainfall = self.simulate_rainfall(n_days)
        return {'temperature': temps, 'rainfall': rainfall['amounts'],
                'mean_temp': temps.mean(), 'total_rain': rainfall['total_rain']}

weather = WeatherSimulator(42)
result = weather.full_weather(n_years=5)
print(f"Mean temperature: {result['mean_temp']:.1f}C")
print(f"Total rainfall: {result['total_rain']:.0f} mm")

# 7. Random sampling
print("\n--- Random Sampling ---")
population = np.arange(100)
sample = rng.choice(population, size=10, replace=False)
print("Sample (no replacement):", sample)

colors = np.array(['red', 'green', 'blue', 'yellow'])
weights = np.array([0.5, 0.25, 0.15, 0.10])
draws = rng.choice(colors, size=1000, p=weights)
for c in colors:
    print(f"  {c}: {np.mean(draws == c):.2%}")

deck = np.arange(52)
rng.shuffle(deck)
print("Shuffled deck (first 10):", deck[:10])

# 8. Portfolio risk simulation
print("\n--- Portfolio Risk Simulation ---")

def portfolio_risk(initial=10000, mean_return=0.07, volatility=0.15,
                   years=10, n_simulations=10000, seed=42):
    rng = np.random.default_rng(seed)
    n_days = years * 252
    daily_return = mean_return / 252
    daily_vol = volatility / np.sqrt(252)
    returns = rng.normal(daily_return, daily_vol, (n_simulations, n_days))
    cumulative_returns = np.cumprod(1 + returns, axis=1)
    portfolio_values = initial * cumulative_returns
    final_values = portfolio_values[:, -1]
    var_95 = np.percentile(final_values, 5)
    prob_loss = np.mean(final_values < initial)
    print(f"Median: ${np.median(final_values):,.0f}")
    print(f"VaR(95%): ${var_95:,.0f}")
    print(f"P(loss): {prob_loss:.1%}")

portfolio_risk(initial_investment=10000)

print("\nModule 8 complete!")
