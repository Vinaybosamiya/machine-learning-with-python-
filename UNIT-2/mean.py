import numpy as np

# x = np.array([1, 2, 3, 4, 5]) 
# x_mean_removed = x - np.mean(x)
# print(x_mean_removed)

X = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

# Remove mean of each column
X_centered = X - np.mean(X, axis=0)
print(X_centered)