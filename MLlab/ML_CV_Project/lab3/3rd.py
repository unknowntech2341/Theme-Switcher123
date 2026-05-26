import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn_extra.cluster import KMedoids

X, _ = load_iris(return_X_y=True)

Xs = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=3, random_state=0)
ykm = km.fit_predict(Xs)

kmd = KMedoids(n_clusters=3, metric='manhattan', random_state=0)
ykmd = kmd.fit_predict(Xs)

print("KMeans:", silhouette_score(Xs, ykm))
print("KMedoids:", silhouette_score(Xs, ykmd))

Xp = PCA(2).fit_transform(Xs)

plt.subplot(1,2,1)
plt.scatter(Xp[:,0], Xp[:,1], c=ykm)
plt.title("KMeans")

plt.subplot(1,2,2)
plt.scatter(Xp[:,0], Xp[:,1], c=ykmd)
plt.title("KMedoids")

plt.show()
