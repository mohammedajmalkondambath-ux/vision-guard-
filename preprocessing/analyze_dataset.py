import os
from pathlib import Path
from PIL import Image
import pandas as pd
from tqdm import tqdm

# ===========================
# CONFIGURATION
# ===========================

DATASET_PATH = Path(r"C:\Users\USER\Downloads\VisionGuard_AI\dataset\raw")
REPORT_PATH = Path(r"C:\Users\USER\Downloads\VisionGuard_AI\dataset\reports")

REPORT_PATH.mkdir(parents=True, exist_ok=True)

VALID_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

# ===========================
# STORAGE
# ===========================

records = []
corrupted_images = []

# ===========================
# ANALYZE
# ===========================

for split in DATASET_PATH.iterdir():

    if not split.is_dir():
        continue

    print(f"\nScanning {split.name}...")

    for disease in split.iterdir():

        if not disease.is_dir():
            continue

        image_files = [
            x for x in disease.iterdir()
            if x.suffix.lower() in VALID_EXTENSIONS
        ]

        for img_path in tqdm(image_files):

            try:

                with Image.open(img_path) as img:

                    width, height = img.size

                    records.append({

                        "split": split.name,
                        "class": disease.name,
                        "filename": img_path.name,
                        "width": width,
                        "height": height,
                        "format": img.format,
                        "mode": img.mode

                    })

            except Exception:

                corrupted_images.append(str(img_path))

# ===========================
# SAVE REPORT
# ===========================

df = pd.DataFrame(records)

df.to_csv(REPORT_PATH / "dataset_report.csv", index=False)

summary = df.groupby(["split", "class"]).agg(

    total_images=("filename", "count"),
    min_width=("width", "min"),
    max_width=("width", "max"),
    min_height=("height", "min"),
    max_height=("height", "max"),
    avg_width=("width", "mean"),
    avg_height=("height", "mean")

).reset_index()

summary.to_csv(REPORT_PATH / "summary_report.csv", index=False)

pd.DataFrame({

    "corrupted_images": corrupted_images

}).to_csv(REPORT_PATH / "corrupted_images.csv", index=False)

print("\n===================================")
print("Dataset Analysis Completed")
print("===================================")

print(f"Images Analysed : {len(df)}")
print(f"Corrupted Images: {len(corrupted_images)}")

print("\nReports saved to:")

print(REPORT_PATH)