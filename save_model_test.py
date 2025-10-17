import tensorflow as tf
import os

source_model_path = "03-Classification/Models/TSModel5"
target_model_path = "03-Classification/Models/TSModel6"

print("📦 Chargement du modèle TSModel5...")

model = tf.keras.models.load_model(source_model_path)
print("✅ Modèle TSModel5 chargé.")

# Créer le dossier s’il n'existe pas
os.makedirs(target_model_path, exist_ok=True)

print("💾 Sauvegarde du modèle sous TSModel6...")
model.save(target_model_path)
print(f"✅ Modèle sauvegardé dans : {target_model_path}")
