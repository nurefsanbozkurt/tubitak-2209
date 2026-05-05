import numpy as np
from sklearn.cluster import MiniBatchKMeans

# --- 1. Spatial feature yükle (49 patch, 512 boyut) ---
spatial_features = np.load(r'C:\Users\Omen\anaconda3\envs\torch_env\dataset\gap_features_2.npy')
# spatial_features boyutu: (N, 49, 512)
N, P, D = spatial_features.shape

# --- 2. Tüm patchleri bir havuza al ---
all_patches_flat = spatial_features.reshape(-1, D)  # (N*49, 512)

# --- 3. BoVW Vocabulary Oluştur ---
k_vocabulary = 200
kmeans = MiniBatchKMeans(n_clusters=k_vocabulary, random_state=42, batch_size=1024)
kmeans.fit(all_patches_flat)

# --- 4. Her resim için histogram oluştur ---
print("Resimler histogramlara dönüştürülüyor")
image_histograms = []
for i in range(N):
    resim_parcalari = spatial_features[i]  # (49, 512)
    labels = kmeans.predict(resim_parcalari)
    
    # Histogram
    hist, _ = np.histogram(labels, bins=range(k_vocabulary + 1))
    
    # Opsiyonel: normalize et (daha stabil LDA/KMeans için)
   # hist = hist / np.sum(hist)
    
    image_histograms.append(hist)

image_histograms = np.array(image_histograms)  # (N, k_vocabulary)
np.save(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\image_histograms_3.npy", image_histograms)

print("Histogramlar başarıyla oluşturuldu")
print("Histogram boyutları:", image_histograms.shape)
print("İlk 5 histogram örneği:\n", image_histograms[:5])