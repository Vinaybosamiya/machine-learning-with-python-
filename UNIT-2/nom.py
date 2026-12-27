from sklearn.preprocessing import MinMaxScaler
import numpy as np
X = np.array([[1, 10],
              [2, 20],
              [3, 30]])
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
print(X_norm)