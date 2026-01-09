import os

FOLDER = r"C:\SumV\FormPhotoExtractor\dataSet\input_forms"
PREFIX = "form"
EXTENSIONS = (".jpg", ".jpeg", ".png")

# Step 1: collect ALL image files
files = []
for f in os.listdir(FOLDER):
    full_path = os.path.join(FOLDER, f)
    if os.path.isfile(full_path) and f.lower().endswith(EXTENSIONS):
        files.append(full_path)

if not files:
    print("❌ No image files found.")
    exit()

print(f"Found {len(files)} image files.")

# Step 2: sort deterministically (creation time → name)
files.sort(key=lambda x: (os.path.getctime(x), x.lower()))

# Step 3: rename EVERYTHING to temp names
temp_paths = []
for i, path in enumerate(files):
    temp_name = os.path.join(FOLDER, f"__reset__{i}.tmp")
    os.rename(path, temp_name)
    temp_paths.append(temp_name)

# Step 4: rename to final clean names
for i, temp_path in enumerate(temp_paths, start=1):
    final_name = os.path.join(FOLDER, f"{PREFIX}_{i:03d}.jpg")
    os.rename(temp_path, final_name)
    print(f"✔ {final_name}")

print("✅ Full renumbering from scratch completed.")
