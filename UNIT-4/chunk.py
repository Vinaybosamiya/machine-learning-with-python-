import pandas as pd
from sklearn.linear_model import SGDClassifier

chk=pd.read_csv("student.csv",chunksize=2)
mdl=SGDClassifier()

for chunk in chk:
    X = chunk[['Hours_Studied']].values
    y = chunk['Pass']
    mdl.partial_fit(X, y,[0,1])
    
print(mdl.predict([[0]]))