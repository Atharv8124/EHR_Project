# -*- coding: utf-8 -*-
# AI-Powered Medical Imaging Enhancement (Module 2)
# Author: Atharv Phatak

import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import pandas as pd
import random

# -------------------------
# 1️⃣ Define folders
# -------------------------
image_root = "medical_images"       # raw images folder
enhanced_root = "enhanced_images"   # output folder
os.makedirs(enhanced_root, exist_ok=True)

# -------------------------
# 2️⃣ Image enhancement function
# -------------------------
def enhance_image(img):
    denoised = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])  # sharpening
    sharpened = cv2.filter2D(denoised, -1, kernel)
    return sharpened

# -------------------------
# 3️⃣ Prepare metadata
# -------------------------
metadata = []

# -------------------------
# 4️⃣ Process each modality
# -------------------------
modalities = [d for d in os.listdir(image_root) if os.path.isdir(os.path.join(image_root, d))]
if not modalities:
    print("No modality folders found in 'medical_images'. Exiting...")
    exit()

for modality in modalities:
    print(f"\nProcessing {modality} images...")
    input_folder = os.path.join(image_root, modality)
    output_folder = os.path.join(enhanced_root, modality)
    os.makedirs(output_folder, exist_ok=True)

    # Load images
    images = []
    for f in os.listdir(input_folder):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            img = cv2.imread(os.path.join(input_folder, f))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (256, 256))
            images.append((f, resized))

    if not images:
        print(f"No images found in {input_folder}. Skipping...")
        continue

    # Enhance images & save
    enhanced_images = []
    for name, img in images:
        enhanced = enhance_image(img)
        enhanced_images.append((name, enhanced))
        save_path = os.path.join(output_folder, name)
        cv2.imwrite(save_path, enhanced)

        # Compute metrics
        psnr_val = psnr(img, enhanced)
        ssim_val = ssim(img, enhanced)
        metadata.append([modality, name, save_path, psnr_val, ssim_val])

    print(f"✅ Saved {len(enhanced_images)} enhanced images to '{output_folder}'.")

    # Show 3 random samples
    sample_images = random.sample(enhanced_images, min(3, len(enhanced_images)))
    for name, enhanced in sample_images:
        original = next(img for n,img in images if n==name)
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.title("Original")
        plt.imshow(original, cmap='gray')
        plt.axis('off')

        plt.subplot(1,2,2)
        plt.title("Enhanced")
        plt.imshow(enhanced, cmap='gray')
        plt.axis('off')
        plt.show()

        # Print metrics
        psnr_val = psnr(original, enhanced)
        ssim_val = ssim(original, enhanced)
        print(f"{name} -> PSNR: {psnr_val:.2f}, SSIM: {ssim_val:.4f}")

# -------------------------
# 5️⃣ Save metadata CSV
# -------------------------
df_meta = pd.DataFrame(metadata, columns=["Modality", "Filename", "Enhanced_File", "PSNR", "SSIM"])
df_meta.to_csv("image_metadata.csv", index=False)
print("\n📊 Metrics saved to 'image_metadata.csv'")
print("✅ All modalities processed successfully!")
