import os
import shutil
from ultralytics import YOLO

# 1. Modeli ve Klasör Yollarını Tanımla
model = YOLO("runs/detect/train-5/weights/best.pt")

girdi_klasoru = "Girdi_Klasoru"
saglam_klasoru = "Saglam_Urunler"
hatali_klasoru = "Hatali_Urunler"

# 2. Çıktı klasörleri bilgisayarda yoksa otomatik oluştur
os.makedirs(saglam_klasoru, exist_ok=True)
os.makedirs(hatali_klasoru, exist_ok=True)

# 3. Girdi klasöründeki tüm dosyaları tek tek tara
resim_listesi = [f for f in os.listdir(girdi_klasoru) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

print(f"Toplam {len(resim_listesi)} adet resim bulundu. Ayıklama işlemi başlıyor...\n")

saglam_sayac = 0
hatali_sayac = 0

for resim_adi in resim_listesi:
    # Resmin tam bilgisayar yolunu bul
    resim_yolu = os.path.join(girdi_klasoru, resim_adi)
    
    # Modelin resmi tahmin etmesini sağla
    results = model(resim_yolu, verbose=False)[0]
    
    # 4. Karar Mekanizması (Kutucuk sayısı > 0 ise hatalıdır)
    if len(results.boxes) > 0:
        # Resmi Hatalı_Urunler klasörüne KOPYALA (Kesmek istersen shutil.move kullanabilirsin)
        hedef_yol = os.path.join(hatali_klasoru, resim_adi)
        shutil.copy(resim_yolu, hedef_yol)
        print(f"❌ {resim_adi} -> HATALI olarak algılandı ve klasörlendi.")
        hatali_sayac += 1
    else:
        # Resmi Saglam_Urunler klasörüne KOPYALA
        hedef_yol = os.path.join(saglam_klasoru, resim_adi)
        shutil.copy(resim_yolu, hedef_yol)
        print(f"✅ {resim_adi} -> SAĞLAM olarak algılandı ve klasörlendi.")
        saglam_sayac += 1

print("\n--- İŞLEM TAMAMLANDI ---")
print(f"Toplam Sağlam Ürün: {saglam_sayac}")
print(f"Toplam Hatalı Ürün: {hatali_sayac}")