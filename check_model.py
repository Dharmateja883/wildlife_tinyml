import cv2, joblib, numpy as np, os

model = joblib.load('model/animal_model.pkl')
scaler = joblib.load('model/scaler.pkl')

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    img = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    win_size = (128, 128)
    block_size = (32, 32)
    block_stride = (16, 16)
    cell_size = (16, 16)
    nbins = 9
    hog_desc = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    hog_feats = hog_desc.compute(gray).flatten()

    hist_b = cv2.calcHist([img],[0],None,[16],[0,256]).flatten()
    hist_g = cv2.calcHist([img],[1],None,[16],[0,256]).flatten()
    hist_r = cv2.calcHist([img],[2],None,[16],[0,256]).flatten()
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

for animal in ['bear','elephant','tiger']:
    correct=0; total=0
    # test only original images (not generated)
    for f in os.listdir(f'dataset/{animal}'):
        if 'gen' in f: continue
        feat = extract_features(f'dataset/{animal}/{f}')
        if feat is None: continue
        pred = model.predict(scaler.transform(feat.reshape(1,-1)))[0]
        proba = round(np.max(model.predict_proba(scaler.transform(feat.reshape(1,-1))))*100,1)
        correct += (pred==animal)
        total += 1
        status = "✓" if pred==animal else "✗"
        print(f'{status} {animal}/{f} -> {pred} ({proba}%)')
    print(f'--- {animal}: {correct}/{total} correct ---\n')
