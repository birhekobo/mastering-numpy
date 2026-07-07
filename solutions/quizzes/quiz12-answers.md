# Quiz 12: Machine Learning with NumPy — Answer Key

**1. Which ML library is built directly on NumPy?**
**Answer: A) scikit-learn**
scikit-learn uses NumPy arrays as its primary data structure.

**2. True or False: NumPy arrays are the primary data structure in scikit-learn.**
**Answer: True**
scikit-learn's API expects feature matrices and target vectors as NumPy arrays.

**3. Fill in the blank: `from sklearn.___ import train_test_split`**
**Answer: model_selection**
`train_test_split` is in `sklearn.model_selection`.

**4. What does linear regression compute?**
**Answer: A) A linear relationship between features and a target**
Linear regression models y as a weighted sum of input features.

**5. True or False: PCA can be implemented using NumPy's SVD.**
**Answer: True**
PCA can be performed via SVD of the centered data matrix.

**6. Fill in the blank: `mse = np.___(y_true, y_pred)`**
**Answer: mean(np.square(...))**
MSE = np.mean((y_true - y_pred)**2).

**7. Which is NOT a common ML preprocessing step?**
**Answer: C) Sentiment analysis**
Sentiment analysis is a task, not a preprocessing step.

**8. True or False: NumPy can implement neural network forward/backward passes.**
**Answer: True**
NumPy's matrix operations are sufficient for implementing neural networks from scratch.

**9. Fill in the blank: `from sklearn.___ import StandardScaler`**
**Answer: preprocessing**
`StandardScaler` is in `sklearn.preprocessing`.

**10. What does one-hot encoding produce?**
**Answer: A) A binary matrix where each column represents a category**
One-hot encoding creates indicator columns for each category.
