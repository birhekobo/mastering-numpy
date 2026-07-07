"""
Module 7: Linear Algebra
Linear algebra: dot, cross, inverse, eig, SVD, determinant, ML applications
"""
import numpy as np

print("="*60)
print("MODULE 7: LINEAR ALGEBRA")
print("="*60)

# 1. Matrix multiplication
print("\n--- Matrix Multiplication ---")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6, 7], [8, 9, 10]])
print("A @ B:\n", A @ B)
print("np.dot(A, B):\n", np.dot(A, B))
print("A.dot(B):\n", A.dot(B))

# Matrix-vector multiplication
A = np.array([[1, 2, 3], [4, 5, 6]])
x = np.array([1, 2, 3])
print("A @ x:", A @ x)

# 2. Dot, cross, outer products
print("\n--- Dot / Cross / Outer ---")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("dot:", np.dot(a, b))
print("cross:", np.cross(a, b))
print("outer:\n", np.outer(a, b))

# 3. Matrix inverse and solving systems
print("\n--- Inverse and Solve ---")
A = np.array([[4, 7], [2, 6]])
A_inv = np.linalg.inv(A)
print("Inverse:\n", A_inv)
print("A @ A_inv:\n", np.round(A @ A_inv, 12))

# Solve Ax = b
A = np.array([[3, 1], [1, 2]])
b = np.array([9, 8])
x = np.linalg.solve(A, b)
print("Solve Ax=b, x =", x)
print("Verification A @ x =", A @ x)

# 4. Eigenvalues and eigenvectors
print("\n--- Eigenvalues/Eigenvectors ---")
A = np.array([[4, -2], [1, 1]])
eigvals, eigvecs = np.linalg.eig(A)
print("Eigenvalues:", eigvals)
print("Eigenvectors:\n", eigvecs)

# Symmetric matrix
A_sym = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
eigvals, eigvecs = np.linalg.eigh(A_sym)
print("Symmetric eigenvalues:", eigvals)
print("Orthogonal check:\n", np.round(eigvecs.T @ eigvecs, 10))

# 5. SVD
print("\n--- SVD ---")
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
U, s, Vt = np.linalg.svd(A)
print("U shape:", U.shape)
print("Singular values:", s)
print("Vt shape:", Vt.shape)

# Low-rank approximation
def low_rank_approx(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

A_approx = low_rank_approx(A, 2)
print(f"Rank-2 approx error: {np.linalg.norm(A - A_approx):.4f}")

# 6. Determinant
print("\n--- Determinant ---")
A = np.array([[3, 4], [5, 6]])
print(f"det(A): {np.linalg.det(A)}")
B = np.array([[1, 2], [2, 4]])
print(f"det(singular): {np.linalg.det(B):.6f}")

# 7. Norms and condition numbers
print("\n--- Norms ---")
v = np.array([3, -4])
print(f"L1 norm: {np.linalg.norm(v, ord=1)}")
print(f"L2 norm: {np.linalg.norm(v, ord=2)}")
print(f"Linf norm: {np.linalg.norm(v, ord=np.inf)}")

A_well = np.array([[1, 0], [0, 1]])
A_poor = np.array([[1, 1], [1, 1.0001]])
print(f"Well-conditioned: {np.linalg.cond(A_well):.2f}")
print(f"Poorly conditioned: {np.linalg.cond(A_poor):.2f}")

# 8. QR, Cholesky
print("\n--- QR and Cholesky ---")
A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
Q, R = np.linalg.qr(A)
print("QR reconstruction matches:", np.allclose(Q @ R, A))

A_pd = np.array([[4, 2], [2, 3]])
L = np.linalg.cholesky(A_pd)
print("Cholesky L:\n", L)
print("L @ L.T matches:\n", L @ L.T)

# 9. Linear Regression via Normal Equation
print("\n--- Linear Regression ---")
rng = np.random.default_rng(42)
n_samples, n_features = 100, 3
X = rng.standard_normal((n_samples, n_features))
true_beta = np.array([2.0, -1.5, 0.5])
y = X @ true_beta + rng.normal(0, 0.5, n_samples)

X_with_intercept = np.column_stack([np.ones(n_samples), X])
XtX = X_with_intercept.T @ X_with_intercept
XTy = X_with_intercept.T @ y
beta_hat = np.linalg.solve(XtX, XTy)
print("Estimated coefficients:", beta_hat)

y_pred = X_with_intercept @ beta_hat
r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
print(f"R-squared: {r_squared:.4f}")

# 10. PCA via SVD
print("\n--- PCA via SVD ---")

def pca_svd(X, n_components):
    X_centered = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components]
    projected = X_centered @ components.T
    explained_var = s[:n_components] ** 2 / (X_centered.shape[0] - 1)
    total_var = np.sum(s ** 2) / (X_centered.shape[0] - 1)
    return {'components': components, 'projected': projected,
            'explained_variance_ratio': explained_var / total_var,
            'singular_values': s[:n_components]}

result = pca_svd(X, 2)
print(f"Explained variance ratio: {result['explained_variance_ratio']}")
print(f"Cumulative: {result['explained_variance_ratio'].sum():.4f}")

print("\nModule 7 complete!")
