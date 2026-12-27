from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier
import numpy as np
# Simple dataset
X = np.array([[1],[2],[3],[4],[5],[6]])   # Hours studied
y = np.array([0,0,0,1,1,1])              # 0=Fail, 1=Pass
# Model
model = DecisionTreeClassifier()
# 3-Fold Cross Validation
kf = KFold(n_splits=3)
accuracies = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    model.fit(X_train, y_train)
    accuracies.append(model.score(X_test, y_test))
print("Accuracies:", accuracies)
print("Average Accuracy:", sum(accuracies)/len(accuracies))