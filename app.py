from flask import Flask, request, jsonify
import torch
import os
import requests

app = Flask(__name__)

# Chemin du modèle
MODEL_PATH = "models/model.pt"
MODEL_URL = "https://drive.google.com/uc?export=download&id=12uD6Qr9SLoMCUq4Apo00ZIMwnBDy9Khl"

# Crée le dossier models si nécessaire
os.makedirs("models", exist_ok=True)

# Fonction pour télécharger le modèle depuis Google Drive
def download_model():
    if os.path.exists(MODEL_PATH):
        print("✅ Modèle déjà présent")
        return
    print("⬇️ Téléchargement du modèle depuis Google Drive...")
    response = requests.get(MODEL_URL, stream=True)
    with open(MODEL_PATH, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)
    print("✅ Modèle téléchargé avec succès")

# Télécharger le modèle si absent
download_model()

# Charger le modèle TorchScript
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    model = torch.jit.load(MODEL_PATH, map_location=device)
    model.eval()
    print("✅ Modèle chargé avec succès")
except Exception as e:
    print(f"⚠️ Impossible de charger le modèle: {e}")
    model = None

@app.route("/")
def home():
    return jsonify({"message": "API TorchScript en ligne 🚀", "mode": "demo" if model is None else "production"})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        data = request.get_json(force=True)
        x = data.get("input", [])
        return jsonify({"prediction": [len(x)]})  # Mode démo
    
    data = request.get_json(force=True)
    try:
        x = torch.tensor(data["input"]).to(device)
        with torch.no_grad():
            y = model(x)
        return jsonify({"prediction": y.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
