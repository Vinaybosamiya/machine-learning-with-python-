from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np

X = np.array([[500, 2],
              [1000, 3],
              [3000, 5]])
# Min-Max Scaling
minmax = MinMaxScaler()
X_minmax = minmax.fit_transform(X)

print(X_minmax)