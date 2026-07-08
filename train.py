import os
from ultralytics import YOLO

def main():
    # 1. Hazır YOLOv8 Nano modelini yüklüyoruz (Küçük ve hızlı bir modeldir)
    # İlk çalıştırmada internetten yolov8n.pt dosyasını otomatik indirecektir.
    model = YOLO("yolov8n.pt") 

    # 2. Model Eğitimi (Training)
    # data: Veri setimizin haritası olan data.yaml dosyasının adı
    # epochs: Veri setinin model üzerinden kaç kez geçeceği (İlk test için 10-20 idealdir)
    # imgsz: Resimlerin boyutu (YOLO varsayılan olarak 640x640 piksel ister)
    # device: Eğer iyi bir Nvidia ekran kartın varsa '0' yazabilirsin, yoksa işlemci (CPU) için silebilirsin.
    print("Eğitim başlıyor...")
    results = model.train(
        data="data.yaml", 
        epochs=15, 
        imgsz=640,
        device=0  # Nvidia GPU kullanmak için. Hata alırsan bu satırı tamamen sil, CPU ile eğitsin.
    )
    print("Eğitim tamamlandı! En iyi model 'runs/detect/train/weights/best.pt' konumuna kaydedildi.")

if __name__ == "__main__":
    main()