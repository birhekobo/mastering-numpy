# Quiz 15: Capstone — Answer Key

**1. What is the typical first step in a NumPy-based data project?**
**Answer: A) Loading and inspecting the data**
Understanding the data through loading and exploratory analysis is always the first step.

**2. True or False: Data cleaning often involves handling missing values.**
**Answer: True**
Handling NaN values, outliers, and inconsistent data is a critical cleaning step.

**3. Fill in the blank: `mask = np.___(arr)  # True where NaN`**
**Answer: isnan**
`np.isnan(arr)` returns a boolean array identifying NaN positions.

**4. What is feature engineering?**
**Answer: A) Creating new input features from existing data**
Feature engineering transforms raw data into better representations for modeling.

**5. True or False: Model evaluation is part of a capstone workflow.**
**Answer: True**
Evaluating model performance is essential for validating results.

**6. Fill in the blank: `rmse = np.___(np.mean((p - a)**2))`**
**Answer: sqrt**
RMSE = sqrt(MSE) = sqrt(mean((predictions - actual)^2)).

**7. Which format is commonly used to save NumPy models/arrays?**
**Answer: A) `.npy` / `.npz`**
`.npy` stores single arrays; `.npz` stores multiple arrays in compressed format.

**8. True or False: Jupyter Notebooks are commonly used for NumPy development.**
**Answer: True**
Jupyter provides an interactive environment ideal for NumPy exploration and prototyping.

**9. Fill in the blank: `np.___('array.npy', arr)`**
**Answer: save**
`np.save('array.npy', arr)` saves an array to a binary file.

**10. What does a complete NumPy capstone workflow typically end with?**
**Answer: A) Communicating results through visualization and reports**
The final step is presenting findings effectively to stakeholders.
