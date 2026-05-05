import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
import cv2

# 1. Veriyi Hazırla
histograms = np.load(r'C:\Users\Omen\anaconda3\envs\torch_env\dataset\image_histograms_3.npy') 
X = histograms[:, :-1] # Sadece özellikler
true_labels = histograms[:, -1] # Varsa gerçek etiketler (kontrol için)

# 2. LDA Modelini Çalıştır (Eğer eğitmediysen)
num_topics = 2
lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
doc_topic_dist = lda.fit_transform(X) # BURASI KRİTİK

# doc_topic_dist boyutu: (Resim Sayısı, 5)
# Örn: 0. satır -> [0.1, 0.8, 0.05, 0.02, 0.03]

print("Her resim için konu olasılıkları hesaplandı.")

# 3. OTONOM GRUPLAMA (Dominant Topic)
# Her resmin en yüksek puana sahip olduğu konuyu buluyoruz.
dominant_topics = np.argmax(doc_topic_dist, axis=1)

# Sonuçları Görelim
for topic_idx in range(num_topics):
    # Bu konunun baskın olduğu resimlerin indekslerini bul
    images_in_this_topic = np.where(dominant_topics == topic_idx)[0]
    count = len(images_in_this_topic)
    
    print(f"\n--- TOPIC {topic_idx + 1} (Grup {topic_idx + 1}) ---")
    print(f"Bu gruba giren toplam resim sayısı: {count}")
    print(f"Örnek resim indeksleri: {images_in_this_topic[:10]} ...")
    
    # 4. BAĞLAM KONTROLÜ (Gerçek etiketlerle kıyaslama - Opsiyonel)
    # Eğer gerçek etiketlerin varsa, bu grubun çoğunlukla hangi türden oluştuğuna bakabiliriz.
    if len(true_labels) > 0:
        group_labels = true_labels[images_in_this_topic]
        # En sık görülen gerçek etiket ne?
        from scipy import stats
        if len(group_labels) > 0:
            mode_result = stats.mode(group_labels, keepdims=True)
            most_common_label = mode_result.mode[0]
            print(f"Bu grubun baskın olduğu gerçek tür (varsa): {most_common_label}")
# Her konunun en iyi temsilcisini bul
for i in range(num_topics):
    # O sütundaki en yüksek değere sahip resmin indeksi
    top_image_idx = np.argmax(doc_topic_dist[:, i])
    score = doc_topic_dist[top_image_idx, i]
    print(f"Topic {i+1} grubunun en iyi temsilcisi: Resim #{top_image_idx} (Skor: {score:.2f})")
    # İstersen burada plt.imshow() ile o resmi ekrana bastırabilirsin.
ilk_resim=true_labels[0]
