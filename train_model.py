import cv2
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
import joblib

data = []
labels = []
dataset = "dataset"

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # HOG via OpenCV
    win_size = (128, 128)
    block_size = (32, 32)
    block_stride = (16, 16)
    cell_size = (16, 16)
    nbins = 9
    hog_desc = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    hog_feats = hog_desc.compute(gray).flatten()

    # Color histograms (normalized)
    hist_b = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
    hist_r = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()
    color = np.concatenate([hist_b, hist_g, hist_r])
    color = color / (color.sum() + 1e-7)

    # Edge density in 4x4 grid
    edges = cv2.Canny(gray, 30, 100)
    edge_feats = []
    h, w = edges.shape
    for i in range(4):
        for j in range(4):
            region = edges[i*h//4:(i+1)*h//4, j*w//4:(j+1)*w//4]
            edge_feats.append(region.mean())

    # Texture (std dev) in 4x4 grid
    texture_feats = []
    for i in range(4):
        for j in range(4):
            region = gray[i*h//4:(i+1)*h//4, j*w//4:(j+1)*w//4]
            texture_feats.append(region.std())

    return np.concatenate([hog_feats, color, edge_feats, texture_feats])

# Load animal classes (bear, elephant, tiger, unknown)
for animal in sorted(os.listdir(dataset)):
    path = os.path.join(dataset, animal)
    if not os.path.isdir(path):
        continue
    count = 0
    for img_name in os.listdir(path):
        feat = extract_features(os.path.join(path, img_name))
        if feat is not None:
            data.append(feat)
            labels.append(animal)
            count += 1
    print(f"{animal}: {count} samples")

if not os.path.isdir("dataset/unknown"):
    print("\n⚠️  No dataset/unknown folder found!")
    print("   Create dataset/unknown/ and add 20+ non-footprint images for better accuracy\n")

data = np.array(data)
labels = np.array(labels)
print(f"\nTotal: {len(data)} samples")

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
scores = cross_val_score(model, data_scaled, labels, cv=cv)
print(f"Cross-val accuracy: {round(scores.mean()*100,2)}%")

model.fit(data_scaled, labels)
print("\nReport:")
print(classification_report(labels, model.predict(data_scaled)))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/animal_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("Saved!")
