import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from sklearn.decomposition import PCA

# 0. Cihaz Ayarı
# Model ve verilerin GPU'da (varsa) çalışmasını sağlar
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- 1. VERİ YÜKLEME VE ÖN İŞLEME (ImageFolder Yöntemi) ---
# ResNet için gerekli dönüşümler
# Dikkat: ToTensor() ve Normalize() adımları otomatik olarak tensör dönüşümünü içerir.
data_transforms = transforms.Compose([
    transforms.Resize(256),              # Görüntüyü 256x256'ya küçült
    transforms.CenterCrop(224),           # Ortadan 224x224 kes (ResNet standardı)
    transforms.ToTensor(),                # Piksel değerlerini [0, 1] aralığına getir ve tensöre çevir
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],       # ImageNet ortalamaları
        std=[0.229, 0.224, 0.225]         # ImageNet standart sapmaları
    )
])

data_dir = r'C:\Users\Omen\anaconda3\envs\torch_env\dataset\gpa_datas' 

# ImageFolder ile veri setini oluştur
# Bu, görselleri yükler ve klasör adlarına göre etiketler atar.
image_dataset = datasets.ImageFolder(data_dir, data_transforms)




# DataLoader'ı oluştur
batch_size = 32
dataloader = DataLoader(
    image_dataset, 
    batch_size=batch_size, 
    shuffle=True, 
    num_workers=0 # num_workers=0 olarak ayarladım, çünkü Windows'ta 4 worker hatalı olabilir.
)

# --- 2. MODEL KURULUMU (TRANSFER LEARNING) ---
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Tüm parametreleri dondur
for param in model.parameters():
    param.requires_grad = False

# Son tam bağlantılı (fc) katmanı değiştir
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 4) # Çıktı boyutunu otomatik olarak bulduğumuz sınıf sayısına ayarla

# Layer 4 ve FC katmanını eğitime aç (Fine-Tuning)
for param in model.layer4.parameters():
    param.requires_grad = True
for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(device) # Modeli cihaza taşı

# --- 3. OPTİMİZASYON VE EĞİTİM DÖNGÜSÜ ---
criterion = nn.CrossEntropyLoss()

# SADECE eğitilebilir parametreleri (Layer 4 ve FC) optimizere ver
trainable_params = [param for param in model.parameters() if param.requires_grad]
optimizer = optim.Adam(trainable_params, lr=1e-5) # Düşük öğrenme oranı

num_epochs = 7
model.train() # Modeli eğitim moduna al
labels_set = [label for _, label in image_dataset]
print("\nFine-Tuning Başlatılıyor")
for epoch in range(num_epochs):
    running_loss = 0.0
    for inputs, labels in dataloader:
        
        # Veri ve etiketleri cihaza taşı
        inputs, labels = inputs.to(device), labels.to(device)
        
        # 1. Gradyanları sıfırla
        optimizer.zero_grad()
        
        # 2. İleri besleme (Forward Pass)
        outputs = model(inputs)
        
        # 3. Kaybı hesapla
        loss = criterion(outputs, labels)
        
        # 4. Geri yayılım (Backward Pass)
        loss.backward()
        
        # 5. Parametreleri güncelle
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
    
    # Epoch sonu kaybı (ortalama)
    epoch_loss = running_loss / len(image_dataset) 
    print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

print("\nFine-Tuning tamamlandı!")

# - - -

# - - - (Yukarıdaki 1, 2 ve 3. bölümler aynı kalacak) - - -
print("\nFine-Tuning tamamlandı!")

# --- 4. ÖZELLİK ÇIKARIMI VE BOYUT İNDİRGEME (PCA) ---

print("\nÖzellik çıkarımı başlatılıyor...")

# 1. Modeli Çıkarım Moduna Al ve Parçala
model.eval() 
# ResNet'in son 2 katmanını (FC ve GAP) atarak (Batch, 512, 7, 7) uzamsal çıktıyı alıyoruz
feature_extractor = nn.Sequential(*list(model.children())[:-2])
feature_extractor = feature_extractor.to(device)

# 2. Çıkarım İçin Yeni (Sıralı) DataLoader
# DİKKAT: Burada shuffle=False olmak zorundadır!
extract_loader = DataLoader(image_dataset, batch_size=32, shuffle=False)

# 3. Dosya yollarını kaydet (Hata ayıklamak için çok önemli)
image_paths = [path for path, label in image_dataset.samples]
np.save(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\gökçe\image_paths_new.npy", image_paths)
print("image_paths_new.npy kaydedildi.")

all_features_list = []
all_labels_list = []

# 4. Çıkarım Döngüsü
with torch.no_grad():
    for inputs, labels in extract_loader:
        inputs = inputs.to(device)
        
        # Çıktı: (batch_size, 512, 7, 7)
        spatial_output = feature_extractor(inputs)
        
        # Boyut Düzenleme: (batch, 512, 49) -> (batch, 49, 512)
        spatial_reshaped = spatial_output.view(spatial_output.size(0), 512, -1).permute(0, 2, 1)
        
        # Tensörleri Numpy'a çevirip listeye ekle
        all_features_list.append(spatial_reshaped.cpu().numpy())
        all_labels_list.extend(labels.numpy())

# 5. Listeleri Tek Bir Numpy Dizisinde Birleştir
# all_features boyutu: (Toplam_Resim_Sayısı, 49, 512)
all_features = np.concatenate(all_features_list, axis=0)
all_labels = np.array(all_labels_list)
N, P, D = all_features.shape

print(f"Başarıyla çıkarılan özellik boyutu: {all_features.shape}")
print(f"Etiket boyutu: {all_labels.shape}")

# 6. PCA ile Boyut İndirgeme (512 -> 50)
print("\nPCA işlemi başlatılıyor (512 -> 50 boyut)...")
pca = PCA(n_components=50, random_state=42)

# PCA'ya vermek için 49 parçayı düzleştir: (N*49, 512)
all_patches_flat = all_features.reshape(-1, D)

# PCA uygula: (N*49, 50)
all_patches_pca = pca.fit_transform(all_patches_flat)

# Tekrar orijinal resim yapısına geri döndür: (N, 49, 50)
features_pca = all_patches_pca.reshape(N, P, -1)

print(f"PCA sonrası özellik boyutu: {features_pca.shape}")

# 7. Diske Kaydetme
# Orijinal (512 boyutlu) özellikleri kaydetmek istersen (isteğe bağlı)
# np.save("gap_features_spatial_512.npy", all_features)

# Asıl kullanacağımız PCA'lı özellikleri ve etiketleri kaydet
np.save(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\gökçe\image_features_pca_new.npy", features_pca)
np.save(r"C:\Users\Omen\anaconda3\envs\torch_env\dataset\gökçe\labels_new.npy", all_labels)

print("\nTüm dosyalar ('image_features_pca_new.npy' ve 'labels_new.npy') başarıyla kaydedildi.")