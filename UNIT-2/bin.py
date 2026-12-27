from sklearn.preprocessing import Binarizer

X = [[-1, 2, 0],
     [ 0, 1, 3]]
binarizer = Binarizer(threshold=0.0)
X_bin = binarizer.fit_transform(X)
print(X_bin)