import os
import shutil

source = "dataset/raw-img"
destination = "dataset/detection/images"

os.makedirs(destination, exist_ok=True)

for animal in os.listdir(source):

    animal_path = os.path.join(source, animal)

    if not os.path.isdir(animal_path):
        continue

    for filename in os.listdir(animal_path):

        src = os.path.join(animal_path, filename)

        if os.path.isfile(src):
            new_name = f"{animal}_{filename}"
            dst = os.path.join(destination, new_name)
            shutil.copy2(src, dst)

    print(animal, "copied successfully")

print("All animal images copied!")