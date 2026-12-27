import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from PIL import Image

img = Image.open("virat.jpg")
img=img.resize((150,150))
img_ar=np.array(img)

px=img_ar.reshape(-1,3)
kms=KMeans(n_clusters=16,random_state=0)
kms.fit(px)

cmp_px = kms.cluster_centers_[kms.labels_]
cmp_img = cmp_px.reshape(img_ar.shape)
print(img_ar.shape)
cmp_img = cmp_img.astype(np.uint8)

# plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("ORG")
plt.imshow(img)
plt.axis("off")

plt.subplot(1,2,2)
plt.title("CMP")
plt.imshow(cmp_img)
plt.axis("off")
plt.show()