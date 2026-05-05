import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
from PIL import Image
import random
import os
import shutil
import numpy as np


# 1. Veriyi Hazırla
histograms = np.load(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\image_histograms_3.npy") 
X = histograms[:, :-1] # Sadece özellikler
true_labels = histograms[:, -1] # Varsa gerçek etiketler (kontrol için)

# 2. LDA Modelini Çalıştır (Eğer eğitmediysen)
num_topics = 4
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


# --- GÖRSEL DEBUG AŞAMASI ---

print("\n--- Görsel Debug Başlıyor ---")

# 1. Dosya Yollarını Yükle (Kendi dosya yoluna göre düzenle)
# Eğer daha önce kaydettiysen bu dosya özelliklerle aynı klasördedir.
try:
    image_paths = np.load(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\gökçe\image_paths_new.npy")
except FileNotFoundError:
    print("HATA: 'image_paths.npy' bulunamadı! Resimleri görselleştirmek için bu dosyaya ihtiyaç var.")
    image_paths = None

if image_paths is not None:
    # 2. Her Konunun "En İyi Temsilcisini" (Kralını) Görselleştir
    fig, axes = plt.subplots(1, num_topics, figsize=(15, 5))
    if num_topics == 1: axes = [axes] # Tek konu varsa listeye çevir hata vermesin
    
    for i in range(num_topics):
        top_image_idx = np.argmax(doc_topic_dist[:, i])
        score = doc_topic_dist[top_image_idx, i]
        
        # Gerçek dosya yolunu bul
        img_path = image_paths[top_image_idx]
        print(f"Topic {i+1} Temsilcisi: {img_path} (Skor: {score:.2f})")
        
        # Resmi çizdir
        img = Image.open(img_path)
        axes[i].imshow(img)
        axes[i].set_title(f"Topic {i+1} En İyi Temsilci\nSkor: {score:.2f}")
        axes[i].axis('off')
        
    plt.tight_layout()
    plt.savefig("lda_en_iyi_temsilciler.png") # Ekranda açılmazsa diye kaydediyoruz
    print("Temsilciler 'lda_en_iyi_temsilciler.png' olarak kaydedildi.")
    plt.show()

    # 3. Kümelerin İçini Karıştıralım (Contamination Check)
    # Her gruptan RASTGELE 5 resim seçip bakalım, grup homojen mi yoksa çorba mı olmuş?
    for topic_idx in range(num_topics):
        images_in_this_topic = np.where(dominant_topics == topic_idx)[0]
        
        # Eğer grupta 5'ten az resim varsa olanı kadarını al
        sample_size = min(5, len(images_in_this_topic))
        random_sample_indices = random.sample(list(images_in_this_topic), sample_size)
        
        fig, axes = plt.subplots(1, sample_size, figsize=(15, 3))
        if sample_size == 1: axes = [axes]
        
        fig.suptitle(f"Topic {topic_idx + 1} Grubundan Rastgele 5 Resim", fontsize=14)
        
        for j, idx in enumerate(random_sample_indices):
            img_path = image_paths[idx]
            img = Image.open(img_path)
            axes[j].imshow(img)
            # Yolun sadece klasör/dosya kısmını yazdıralım ki sığsın
            kisa_isim = img_path.split("\\")[-2:] 
            axes[j].set_title("/".join(kisa_isim), fontsize=8)
            axes[j].axis('off')
            
        plt.tight_layout()
        plt.savefig(f"lda_topic_{topic_idx+1}_rastgele_ornekler.png")
        print(f"Topic {topic_idx+1} rastgele örnekleri kaydedildi.")
        plt.show()

# --- 5. FİZİKSEL KLASÖRLERE AYIRMA AŞAMASI ---

print("\n--- Resimler Klasörlere Kopyalanıyor ---")

# 1. Dosya yollarını yükle (Eğer daha önce yüklemediysen)
try:
    image_paths = np.load(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\gökçe\image_paths_new.npy")
except FileNotFoundError:
    print("HATA: 'image_paths.npy' bulunamadı!")
    image_paths = None

if image_paths is not None:
    # 2. Ana çıktı klasörünü belirle
    # Bu klasör yoksa otomatik oluşturulacak
    output_base_dir = r'C:\Users\Omen\anaconda3\envs\torch_env\dataset\LDA_Sonuclari'
    os.makedirs(output_base_dir, exist_ok=True)
    
    print(f"Sonuçlar şuraya kopyalanacak: {output_base_dir}")
    
    # Tüm resimleri döngüye al
    for i, path in enumerate(image_paths):
        # Bu resmin ait olduğu konuyu bul
        topic_idx = dominant_topics[i]
        
        # O konu için klasör yolunu oluştur (Örn: ...\LDA_Sonuclari\Topic_1)
        topic_folder = os.path.join(output_base_dir, f"Topic_{topic_idx + 1}")
        os.makedirs(topic_folder, exist_ok=True)
        
        # Kırılganlık Koruması: Aynı isimli dosyalar birbirinin üstüne yazılmasın diye
        # Orijinal klasör adını (kelebek, araba vs.) dosya isminin başına ekliyoruz.
        # Örn: "1.jpg" -> "kelebek_1.jpg"
        orijinal_klasor_adi = os.path.basename(os.path.dirname(path))
        dosya_adi = os.path.basename(path)
        yeni_dosya_adi = f"{orijinal_klasor_adi}_{dosya_adi}"
        
        hedef_yol = os.path.join(topic_folder, yeni_dosya_adi)
        
        # Resmi orijinal yerinden alıp yeni klasöre KOPYALA (Taşıma yapmıyoruz ki verin bozulmasın)
        try:
            shutil.copy(path, hedef_yol)
        except Exception as e:
            print(f"Kopyalama hatası: {path} -> {e}")
            
    print("\n✅ İşlem Tamamlandı!")
    print(f"Tüm fotoğrafları bilgisayarındaki şu klasörden inceleyebilirsin: {output_base_dir}")