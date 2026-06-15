"""
Downloads animal footprint images using DuckDuckGo image search.
Run: python download_images.py
"""
import os
import urllib.request
import urllib.parse
import json
import time

def download_images(query, folder, count=30):
    os.makedirs(folder, exist_ok=True)
    existing = len(os.listdir(folder))
    print(f"Downloading {count} images for '{query}' into {folder}/")

    headers = {'User-Agent': 'Mozilla/5.0'}
    url = f"https://duckduckgo.com/i.js?q={urllib.parse.quote(query)}&o=json&s=0"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        results = data.get('results', [])
    except Exception as e:
        print(f"Search failed: {e}")
        return

    saved = 0
    for i, item in enumerate(results[:count]):
        img_url = item.get('image', '')
        if not img_url:
            continue
        ext = img_url.split('.')[-1].split('?')[0]
        if ext.lower() not in ['jpg','jpeg','png']:
            ext = 'jpg'
        filename = os.path.join(folder, f"{os.path.basename(folder)}{existing+saved+1}.{ext}")
        try:
            req = urllib.request.Request(img_url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as r:
                with open(filename, 'wb') as f:
                    f.write(r.read())
            saved += 1
            print(f"  [{saved}] saved {filename}")
            time.sleep(0.3)
        except Exception as e:
            print(f"  skip: {e}")

    print(f"Done: {saved} images saved\n")

download_images("bear paw print footprint track soil", "dataset/bear", 40)
download_images("elephant footprint track mud ground", "dataset/elephant", 40)
download_images("tiger paw print footprint track mud", "dataset/tiger", 40)
print("All done! Now run: python train_model.py")
