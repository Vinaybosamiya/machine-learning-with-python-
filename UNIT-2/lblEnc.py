from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
data = ["Green",5,"Black",-1,"",0]
encoded = le.fit_transform(data)
print(encoded)
print(le.classes_)