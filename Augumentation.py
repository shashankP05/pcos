import os
import cv2
import imgaug.augmenters as iaa
from tqdm import tqdm
import shutil

# Main folder path
main_folder = "train"  # replace this with your folder path

# List subfolders
subfolders = [os.path.join(main_folder, d) for d in os.listdir(main_folder) if os.path.isdir(os.path.join(main_folder, d))]

# Count images in each subfolder
img_counts = {sub: len([f for f in os.listdir(sub) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) for sub in subfolders}
max_count = max(img_counts.values())
min_subfolder = min(img_counts, key=img_counts.get)

print(f"Subfolder with fewer images: {min_subfolder}")
print(f"Target image count: {max_count}")




# Define augmentations
augmenters = [
    iaa.Fliplr(1.0),                  # Horizontal Flip
    iaa.Flipud(1.0),                  # Vertical Flip
    iaa.Affine(rotate=20)             # 20-degree Rotation
]


# Get list of images in the folder with fewer images
image_files = [f for f in os.listdir(min_subfolder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]



# How many images to generate
images_needed = max_count - len(image_files)
aug_index = 0





# Augment and save
while images_needed > 0:
    for img_file in tqdm(image_files, desc="Augmenting"):
        if images_needed <= 0:
            break
        img_path = os.path.join(min_subfolder, img_file)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        aug_img = augmenters[aug_index % len(augmenters)](image=img)
        aug_img = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
        aug_name = f"{min_subfolder}/aug_{aug_index}_{img_file}"
        cv2.imwrite(aug_name, aug_img)

        aug_index += 1
        images_needed -= 1






















