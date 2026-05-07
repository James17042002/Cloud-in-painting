import os
import numpy as np
from PIL import Image

cloud_dir = 'clouds'
paths = [os.path.join(cloud_dir, f) for f in os.listdir(cloud_dir) if f.endswith('.png')]

coverages = []
for p in paths:
    cloud_pil = Image.open(p).convert('RGB')
    cloud_np = np.array(cloud_pil).astype(np.float32)
    mask = (np.mean(cloud_np, axis=2) > 1.0)
    coverage = np.mean(mask) * 100
    coverages.append(coverage)

bins = [0, 20, 40, 60, 80, 100]
hist, _ = np.histogram(coverages, bins=bins)
print("Cloud coverage distribution:")
for i in range(len(bins)-1):
    print(f"{bins[i]}% - {bins[i+1]}%: {hist[i]} patches")
