# Module 8: Random Number Generation — Solutions

## Exercise 1: Random Floats
```python
np.random.seed(42)
print(np.random.random(10))
```

## Exercise 2: Random Integers
```python
np.random.seed(42)
print(np.random.randint(1, 101, (3, 3)))
```

## Exercise 3: Normal Distribution Samples
```python
np.random.seed(42)
samples = np.random.normal(5, 2, 1000)
print(f"Mean: {samples.mean():.2f}, Std: {samples.std():.2f}")
```

## Exercise 4: Monte Carlo Estimation of Pi
```python
np.random.seed(42)
x = np.random.uniform(-1, 1, 100000)
y = np.random.uniform(-1, 1, 100000)
inside = (x**2 + y**2) <= 1
print(f"Estimated pi: {4 * inside.mean():.4f}")
```

## Exercise 5: Dice Roll Simulation
```python
np.random.seed(42)
rolls = np.random.randint(1, 7, 10000)
faces, counts = np.unique(rolls, return_counts=True)
for f, c in zip(faces, counts):
    print(f"Face {f}: {c}")
```

## Exercise 6: Two Dice Sum
```python
np.random.seed(42)
rolls = np.random.randint(1, 7, (50000, 2))
sums = rolls.sum(axis=1)
most_common = np.bincount(sums)[2:].argmax() + 2
prob = np.bincount(sums)[most_common] / 50000
print(f"Most common sum: {most_common} (probability: {prob:.3f})")
```

## Exercise 7: Random Choice with Probabilities
```python
np.random.seed(42)
items = ['A', 'B', 'C', 'D']
probs = [0.1, 0.4, 0.3, 0.2]
draws = np.random.choice(items, size=1000, p=probs)
for item in items:
    print(f"{item}: {(draws == item).sum()}")
```

## Exercise 8: Shuffle
```python
arr = np.arange(10)
np.random.seed(42)
np.random.shuffle(arr)
print("After shuffle:", arr)
arr.sort()
print("After sort:", arr)
```

## Exercise 9: Permutation
```python
arr = np.arange(10)
np.random.seed(42)
perm = np.random.permutation(arr)
print("Original:", arr)
print("Permuted:", perm)
print("Original unchanged:", arr)
```

## Exercise 10: Challenge — Random Walk
```python
np.random.seed(42)
steps = np.random.randint(0, 4, 10000)
dx = np.where((steps == 0) | (steps == 1), np.where(steps == 0, 1, -1), 0)
dy = np.where((steps == 2) | (steps == 3), np.where(steps == 2, 1, -1), 0)
walk = np.cumsum(np.column_stack([dx, dy]), axis=0)
print("Final position:", tuple(walk[-1]))
print("Max distance:", np.sqrt((walk**2).sum(axis=1)).max())
```
