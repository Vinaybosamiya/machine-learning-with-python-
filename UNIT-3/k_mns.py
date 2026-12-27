import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

x=np.array([[120,60],[130,65],[150,75],[145,72],[142,71]])
kms=KMeans(n_clusters=2,random_state=0)
kms.fit(x)
print("LBL",kms.labels_)
print("CENTER",kms.cluster_centers_)

plt.scatter(x[:,0], x[:,1], c=kms.labels_)
plt.scatter(kms.cluster_centers_[:,0],kms.cluster_centers_[:,1],color='red', marker='X')
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("K-Means Clustering")
plt.show()