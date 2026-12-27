from sklearn.svm import SVC

# Input data
X= [[8],[1],[7],[6],[2],[3]]
y=[1,0,1,1,0,0] # 0=Fail, 1=Pass
# Train SVM
model = SVC(kernel='linear')
model.fit(X, y)
# Predict
print(model.predict([[4.5]]))  # New student with 5 hours study
