from sklearn.metrics import confusion_matrix
a=[1,1,1,1,1,1]
p=[0,1,1,1,0,1]

data=confusion_matrix(a,p)
print(data)