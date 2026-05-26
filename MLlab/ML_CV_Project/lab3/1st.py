import pandas as pd
import requests, io
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

urls = [
"https://raw.githubusercontent.com/sharmaroshan/Mall-Customer-Segmentation-Dataset/master/Mall_Customers.csv",
"https://raw.githubusercontent.com/selva86/datasets/master/Mall_Customers.csv"
]

df = None
for u in urls:
    try:
        r = requests.get(u, timeout=10)
        if r.status_code == 200:
            df = pd.read_csv(io.StringIO(r.text))
            print("Online Dataset Loaded")
            break
    except:
        pass

if df is None:
    print("Using Offline Synthetic Data")
    X, _ = make_blobs(n_samples=200, centers=5, random_state=0)
else:
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

Xs = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=5, random_state=0)
y = km.fit_predict(Xs)

print("Silhouette:", silhouette_score(Xs, y))

plt.scatter(Xs[:,0], Xs[:,1], c=y)
plt.scatter(km.cluster_centers_[:,0], km.cluster_centers_[:,1],
            s=200, marker='X')
plt.show()
