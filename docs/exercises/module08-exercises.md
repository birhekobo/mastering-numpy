# Module 8: Random Number Generation — Exercises

## Exercise 1: Random Floats
Generate 10 random floats uniformly distributed between 0 and 1 using `np.random.random`.

```{admonition} Tip
:class: tip
`np.random.random(10)` returns values in [0, 1).
```

**Expected output (values will vary):**
```
[0.3745 0.9507 0.7320 0.5987 0.1560 0.1560 0.0581 0.8662 0.6011 0.7081]
```

## Exercise 2: Random Integers
Generate a 3x3 matrix of random integers between 1 and 100 (inclusive) using `np.random.randint`.

```{admonition} Tip
:class: tip
`np.random.randint(1, 101, (3, 3))` — the upper bound is exclusive.
```

**Expected output (values will vary):**
```
[[45 12 38]
 [19 50 11]
 [42 25 16]]
```

## Exercise 3: Normal Distribution Samples
Generate 1000 samples from N(5, 2) — mean 5, standard deviation 2. Print the empirical mean and std.

```{admonition} Tip
:class: tip
`np.random.normal(5, 2, 1000)`.
```

**Expected output (approximate):**
```
Mean: 4.98, Std: 1.96
```

## Exercise 4: Monte Carlo Estimation of Pi
Estimate pi using Monte Carlo: generate 100,000 random (x, y) points in the unit square [-1, 1] x [-1, 1], count how many fall inside the unit circle, and estimate pi as `4 * count / total`.

```{admonition} Tip
:class: tip
`x = np.random.uniform(-1, 1, 100000)`; `y = np.random.uniform(-1, 1, 100000)`; `inside = (x**2 + y**2) <= 1`.
```

**Expected output (approximate):**
```
Estimated pi: 3.1416
```

## Exercise 5: Dice Roll Simulation
Simulate 10,000 rolls of a fair 6-sided die. Compute the frequency of each face.

```{admonition} Tip
:class: tip
`rolls = np.random.randint(1, 7, 10000)`; use `np.bincount(rolls)` or `np.unique(..., return_counts=True)`.
```

**Expected output (approximate):**
```
Face 1: 1685
Face 2: 1650
Face 3: 1672
Face 4: 1661
Face 5: 1680
Face 6: 1652
```

## Exercise 6: Two Dice Sum
Simulate 50,000 rolls of two dice. Compute the sum distribution. Find the most common sum and its probability.

```{admonition} Tip
:class: tip
`rolls = np.random.randint(1, 7, (50000, 2)); sums = rolls.sum(axis=1)`. Use `np.bincount(sums)[2:]` (start from sum=2).
```

**Expected output (approximate):**
```
Most common sum: 7 (probability: 0.166)
```

## Exercise 7: Random Choice with Probabilities
Given items `['A', 'B', 'C', 'D']` with probabilities `[0.1, 0.4, 0.3, 0.2]`, simulate 1000 draws using `np.random.choice`. Count occurrences.

```{admonition} Tip
:class: tip
`np.random.choice(items, size=1000, p=probs)`.
```

**Expected output (approximate):**
```
A: 98   B: 412   C: 295   D: 195
```

## Exercise 8: Shuffle
Given `arr = np.arange(10)`, shuffle it in-place using `np.random.shuffle`. Then sort it back.

```{admonition} Tip
:class: tip
`np.random.shuffle(arr)` modifies the array in place. `arr.sort()` restores order.
```

**Expected output:**
```
After shuffle: [3 8 0 5 2 9 4 1 7 6]
After sort:    [0 1 2 3 4 5 6 7 8 9]
```

## Exercise 9: Permutation
Create `arr = np.arange(10)`. Use `np.random.permutation` to get a randomly permuted copy (without modifying the original).

```{admonition} Tip
:class: tip
`perm = np.random.permutation(arr)` returns a new shuffled array.
```

**Expected output:**
```
Original: [0 1 2 3 4 5 6 7 8 9]
Permuted: [7 2 9 4 1 6 0 8 3 5]
Original unchanged: [0 1 2 3 4 5 6 7 8 9]
```

## Exercise 10: Challenge — Random Walk
Simulate a 2D random walk with 10,000 steps: start at (0, 0), at each step move randomly one unit in one of four directions (up, down, left, right). Compute the final position and the maximum distance from the origin.

```{admonition} Tip
:class: tip
Generate random directions: `steps = np.random.randint(0, 4, 10000)`; map to dx, dy arrays; `walk = np.cumsum(np.column_stack([dx, dy]), axis=0)`; compute distances from origin.
```

**Expected output (approximate):**
```
Final position: (12, -8)
Max distance from origin: 45.6
```
