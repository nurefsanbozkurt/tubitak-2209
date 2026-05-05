import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


features = np.load(r'C:\Users\Omen\anaconda3\envs\torch_env\dataset\image_histograms_2.npy') 

#  PCA
pca = PCA(n_components=3)
reduced_features = pca.fit_transform(features)
print("PCA sonrası shape:", reduced_features.shape)
#  K-MEANS
k_groups = 2
kmeans = KMeans(n_clusters=k_groups, random_state=42)
cluster_labels = kmeans.fit_predict(features)

# GÖRSELLEŞTİRME
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_title(f"Visual BoW: K-Means (3D)")

for c_id in range(k_groups):
    idxs = np.where(cluster_labels == c_id)[0]
    ax.scatter(
        reduced_features[idxs, 0],
        reduced_features[idxs, 1],
        reduced_features[idxs, 2],
        s=40, alpha=0.7, label=f"Küme {c_id}"
    )

ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.set_zlabel('PCA 3')
ax.legend()

plt.tight_layout()


output_file = "kmeans_3d_ciktisi_2.png"
plt.savefig(output_file, dpi=300) 
print(f"Grafik kaydedildi: {output_file}")
