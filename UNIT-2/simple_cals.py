import numpy as np
from sklearn.linear_model import LogisticRegression

x = np.array([[1],[2],[3],[4]])
out=np.array([0,0,1,1])
ans=LogisticRegression()
ans.fit(x,out)
res=ans.predict([[2.4]])
print(res)