# Name : Atharv Phatak
# Project: AI-Powered Enhanced EHR Imaging & Documentation System
# Module 1: Complete Data Collection & Preprocessing

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os

# -----------------------------
# Paths
# -----------------------------
ehr_folder = "EHR"
structured_path = os.path.join(ehr_folder, "structured.csv")
unstructured_path = os.path.join(ehr_folder, "unstructured.csv")
image_folder = "medical_images"

# -----------------------------
# 1. Structured EHR Data
# -----------------------------
print("\n--- Loading Structured Data ---")
if not os.path.exists(structured_path):
    print(f"Error: {structured_path} not found!")
    exit()

df = pd.read_csv(structured_path)
df.columns = df.columns.str.strip()

print("\nColumns in structured.csv:")
print(df.columns.tolist())
print("\nSample of structured data:")
print(df.head())

# Encode categorical columns if they exist
categorical_cols = ['gender', 'ethnicity', 'unitstaytype', 'hospitaldischargestatus']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype('category').cat.codes

# Convert numeric columns
numeric_cols = ['age', 'admissionheight', 'admissionweight', 'dischargeweight']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# -----------------------------
# 2. Visualizations (numeric only)
# -----------------------------
numeric_df = df.select_dtypes(include=np.number)
if not numeric_df.empty:
    plt.figure(figsize=(10,8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.show()

    if 'age' in numeric_df.columns:
        plt.figure(figsize=(6,4))
        sns.histplot(numeric_df['age'], bins=10)
        plt.title('Age Distribution')
        plt.show()

# -----------------------------
# 3. Unstructured EHR Data
# -----------------------------
print("\n--- Loading Unstructured Data ---")
if os.path.exists(unstructured_path):
    unstructured_df = pd.read_csv(unstructured_path)
    unstructured_df.columns = unstructured_df.columns.str.strip()
    if 'Text' in unstructured_df.columns:
        print("\nSample unstructured notes:")
        for i, note in enumerate(unstructured_df['Text'].head(3), 1):
            cleaned = note.lower().replace('.', '')
            print(f"- {cleaned}")
    else:
        print("Warning: 'Text' column not found in unstructured CSV.")
else:
    print(f"Warning: {unstructured_path} not found! Skipping unstructured data preprocessing.")

# -----------------------------
# 4. ICD-10 Codes Example
# -----------------------------
print("\n--- ICD-10 Codes Example ---")
icd_codes = {
    "J18.9": "Pneumonia, unspecified organism",
    "I10": "Essential (primary) hypertension",
    "E11.9": "Type 2 diabetes mellitus without complications"
}
for code, desc in icd_codes.items():
    print(f"{code}: {desc}")

# -----------------------------
# 5. Medical Imaging Preprocessing
# -----------------------------
print("\n--- Medical Imaging Preprocessing ---")
modality_sizes = {
    "xray": (256, 256),
    "CT": (128, 128),
    "MRI": (128, 128),
    "Ultrasound": (128, 128)
}

image_metadata = []

if not os.path.exists(image_folder):
    os.makedirs(image_folder)
    print("Add images in JPG/PNG format into medical_images folder.")
else:
    for modality, size in modality_sizes.items():
        modality_path = os.path.join(image_folder, modality)
        if not os.path.exists(modality_path):
            print(f"Skipping {modality}: folder not found.")
            continue

        processed_folder = os.path.join(modality_path, "processed")
        os.makedirs(processed_folder, exist_ok=True)

        image_files = [f for f in os.listdir(modality_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if not image_files:
            print(f"No images found in {modality_path}")
            continue

        print(f"\nProcessing {len(image_files)} images in {modality}...")
        for img_file in image_files:
            img_path = os.path.join(modality_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: cannot read {img_file}")
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, size)
            save_path = os.path.join(processed_folder, f"processed_{img_file}")
            cv2.imwrite(save_path, resized)

            # Try to link patient/unit ID from filename
            patient_id = img_file.split("_")[0] if "_" in img_file else None

            # Save metadata
            image_metadata.append({
                "modality": modality,
                "original_file": img_file,
                "processed_file": save_path,
                "patient_id": patient_id
            })
            print(f"Processed image saved: {save_path}")

# Save metadata CSV
if image_metadata:
    metadata_df = pd.DataFrame(image_metadata)
    metadata_csv_path = os.path.join(image_folder, "image_metadata.csv")
    metadata_df.to_csv(metadata_csv_path, index=False)
    print(f"\nImage metadata saved: {metadata_csv_path}")

print("\nAll Module 1 preprocessing steps completed successfully!")
