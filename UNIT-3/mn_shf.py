import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift

x=np.array([[120,60],[130,65],[150,75],[145,72],[142,71]])
ms=MeanShift()
ms.fit(x)
# print("LBL",ms.labels_)
# print("CENTER",ms.cluster_centers_)

plt.scatter(x[:,0], x[:,1], c=ms.labels_)
plt.scatter(ms.cluster_centers_[:,0],ms.cluster_centers_[:,1],color='red', marker='X')
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("MeanShift Clustering")
plt.show()