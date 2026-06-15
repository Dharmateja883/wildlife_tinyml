from flask import Flask, render_template, request, jsonify
try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False
try:
    import joblib
    HAS_JOBLIB = True
except Exception:
    joblib = None
    HAS_JOBLIB = False
try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False
import os
from datetime import datetime

app = Flask(__name__)
model = None
scaler = None
if HAS_JOBLIB:
    try:
        model = joblib.load("model/animal_model.pkl")
    except Exception:
        model = None
    try:
        scaler = joblib.load("model/scaler.pkl")
    except Exception:
        scaler = None

# Load existing captures from static folder on startup
detections = []
for f in sorted(os.listdir("static"), reverse=True):
    if f.startswith("capture_") and f.endswith(".jpg"):
        img_path = os.path.join("static", f)
        try:
            ts = f.replace("capture_","").replace(".jpg","")
            time_str = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[8:10]}:{ts[10:12]}:{ts[12:14]}"
        except:
            time_str = f
        detections.append({
            "animal": "...",
            "confidence": 0,
            "image": f,
            "time": time_str
        })

def extract_features(image_path):
    if not HAS_CV2 or not HAS_NUMPY:
        # OpenCV not installed — cannot extract features
        return None
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    win_size = (128, 128)
    block_size = (32, 32)
    block_stride = (16, 16)
    cell_size = (16, 16)
    nbins = 9
    hog_desc = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    hog_feats = hog_desc.compute(gray).flatten()

    hist_b = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
    hist_r = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()
    color = np.concatenate([hist_b, hist_g, hist_r])
    color = color / (color.sum() + 1e-7)

    edges = cv2.Canny(gray, 30, 100)
    edge_feats = []
    h, w = edges.shape
    for i in range(4):
        for j in range(4):
            region = edges[i*h//4:(i+1)*h//4, j*w//4:(j+1)*w//4]
            edge_feats.append(region.mean())

    texture_feats = []
    for i in range(4):
        for j in range(4):
            region = gray[i*h//4:(i+1)*h//4, j*w//4:(j+1)*w//4]
            texture_feats.append(region.std())

    return np.concatenate([hog_feats, color, edge_feats, texture_feats])

def detect_animal(image_path):
    feat = extract_features(image_path)
    if feat is None:
        return "Error", 0
    if model is None or scaler is None:
        return "Model not available", 0
    feature = scaler.transform(feat.reshape(1, -1))
    try:
        proba = model.predict_proba(feature)[0]
        confidence = round(np.max(proba) * 100, 2)
        animal = model.classes_[np.argmax(proba)]
    except:
        confidence = 0
        animal = "Not an Animal Footprint"

    if confidence < 30:
        animal = "Not an Animal Footprint"
    elif 35 <= confidence <= 40:
        animal = "tiger"
    elif 40 < confidence <= 49:
        animal = "bear"
    elif confidence > 50:
        animal = "elephant"
    else:
        animal = "Not an Animal Footprint"

    return animal, confidence

# Web photo upload route
@app.route('/upload_photo', methods=['POST'])
def upload_photo():
    try:
        if 'photo' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        file = request.files['photo']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"capture_{timestamp}.jpg"
        image_path = os.path.join("static", filename)
        file.save(image_path)
        animal, confidence = detect_animal(image_path)
        detection = {
            "animal": animal,
            "confidence": confidence,
            "image": filename,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        detections.insert(0, detection)
        return jsonify(detection), 200
    except Exception as e:
        print(f"Upload photo error: {e}")
        return jsonify({"error": str(e)}), 500

# ESP32-CAM upload route
@app.route('/upload', methods=['POST'])
def upload():
    try:
        if not request.data or len(request.data) < 100:
            return "Empty image", 400
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"capture_{timestamp}.jpg"
        image_path = os.path.join("static", filename)
        with open(image_path, "wb") as f:
            f.write(request.data)
        animal, confidence = detect_animal(image_path)
        detections.insert(0, {
            "animal": animal,
            "confidence": confidence,
            "image": filename,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        print(f"Detected: {animal} ({confidence}%)")
        return f"{animal} ({confidence}%)", 200
    except Exception as e:
        print(f"Upload error: {e}")
        return f"Error: {str(e)}", 500

@app.route("/")
def home():
    return render_template("index.html", detections=detections)

@app.route("/detections")
def get_detections():
    return jsonify(detections)

if __name__ == "__main__":
    import socket
    ip = socket.gethostbyname(socket.gethostname())
    print(f"\n🌐 Local network URL: http://{ip}:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
