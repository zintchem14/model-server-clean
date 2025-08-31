from flask import Flask, request, jsonify
import torch

app = Flask(__name__)

# Chemin du modèle (si présent)
MODEL_PATH = "models/model.pt"

model = None
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

try:
    # Essayer de charger le modèle s'il existe
    model = torch.jit.load(MODEL_PATH, map_location=device)
    model.eval()
    print("✅ Modèle chargé avec succès")
except Exception:
    print("⚠️ Aucun modèle trouvé, API en mode DEMO")
    model = None

@app.route("/")
def home():
    return jsonify({"message": "API TorchScript en ligne 🚀", "mode": "demo" if model is None else "production"})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        # Mode démo → retourne un résultat factice
        data = request.get_json(force=True)
        x = data.get("input", [])
        return jsonify({"prediction": [len(x)]})  # renvoie juste la taille de l'entrée
    
    # Mode production → utilise le vrai modèle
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
