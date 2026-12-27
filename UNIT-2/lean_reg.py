import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# Sample data
X = np.array([3,4,5,6]).reshape(-1, 1)
y = np.array([45,56,70,80])
# Create and train the model
model = LinearRegression()
model.fit(X, y)
# Predictions
y_pred = model.predict(X) # y=model.predict([[9]]) ==>print (y)
# Plot the data points
plt.scatter(X, y, color='blue', label='Actual Data')
# Plot the regression line
plt.plot(X, y_pred, color='red', label='Regression Line')
# Labels and title
plt.xlabel('X values')
plt.ylabel('Y values')
plt.title('Linear Regression Example')
plt.legend()
plt.show()