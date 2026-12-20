
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import models, transforms
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LOGO_PATH = os.path.join(
    BASE_DIR,
    "assets",
    "logo.png"
)
# Load application logo
logo_image = Image.open(
    LOGO_PATH
).convert("RGBA")


# =====================================
# 1. LOAD MOBILENETV2 MODEL
# =====================================

MODEL_PATH = "models/mobilenet_animal.pth"
LOGO_PATH = "assets/logo.png"

DEVICE = torch.device("cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

class_names = checkpoint["class_names"]
IMAGE_SIZE = checkpoint["image_size"]

animal_names = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel"
}

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("MobileNetV2 loaded successfully!")


# =====================================
# 2. IMAGE PREPROCESSING
# =====================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================
# 3. GLOBAL VARIABLES
# =====================================

selected_image = None
photo = None
logo_photo = None

BG = "#15A54A"
NAVY = "#166D0F"
BLUE = "#268C10"
GREEN = "#15803D"
WHITE = "#FFFFFF"
DARK = "#679177"
GRAY = "#64748B"


# =====================================
# 4. SELECT IMAGE
# =====================================

def select_image():

    global selected_image, photo

    path = filedialog.askopenfilename(
        title="Choose Animal Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not path:
        return

    try:

        selected_image = path

        img = Image.open(path).convert("RGB")
        img.thumbnail((380, 260))

        photo = ImageTk.PhotoImage(img)

        image_label.config(
            image=photo,
            text=""
        )

        filename_label.config(
            text=os.path.basename(path)
        )

        result_label.config(
            text="Ready for identification",
            fg=GRAY
        )

        confidence_label.config(text="")

        status_label.config(
            text="Image selected successfully"
        )

    except Exception as e:

        messagebox.showerror(
            "Image Error",
            str(e)
        )


# =====================================
# 5. IDENTIFY ANIMAL
# =====================================

def identify_animal():

    if not selected_image:

        messagebox.showwarning(
            "No Image",
            "Please select an animal image first."
        )

        return

    try:

        image = Image.open(
            selected_image
        ).convert("RGB")

        image_tensor = transform(image)

        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(DEVICE)

        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        predicted_index = prediction.item()

        animal_class = class_names[predicted_index]

        animal = animal_names.get(
            animal_class,
            animal_class.capitalize()
        )

        confidence_value = confidence.item() * 100

        # =================================
        # UNKNOWN ANIMAL DETECTION
        # =================================

        CONFIDENCE_THRESHOLD = 80.0

        if confidence_value < CONFIDENCE_THRESHOLD:

            result_label.config(
                text="Unknown Animal",
                fg="red"
            )

            confidence_label.config(
                text=f"Confidence: {confidence_value:.2f}%",
                fg="red"
            )

            status_label.config(
                text="This animal is not supported by our model."
            )

            return

        # =================================
        # RECOGNIZED ANIMAL
        # =================================

        result_label.config(
            text=animal,
            fg=GREEN
        )

        confidence_label.config(
            text=f"Confidence: {confidence_value:.2f}%",
            fg=BLUE
        )

        status_label.config(
            text="Identification completed!"
        )

    except Exception as e:

        messagebox.showerror(
            "Prediction Error",
            str(e)
        )


# =====================================
# 6. RESET IMAGE
# =====================================

def reset_image():

    global selected_image, photo

    selected_image = None
    photo = None

    image_label.config(
        image="",
        text="Select an animal image",
        fg=GRAY
    )

    filename_label.config(
        text="No image selected"
    )

    result_label.config(
        text="Your result will appear here",
        fg=GRAY
    )

    confidence_label.config(text="")

    status_label.config(
        text="Ready to identify an animal"
    )


# =====================================
# 7. MAIN WINDOW
# =====================================

root = tk.Tk()


root.title("Animal Identification System")
root.geometry("760x720")
root.minsize(650, 650)
root.configure(bg=BG)

logo_photo = None

if os.path.exists(LOGO_PATH):

    logo_image = Image.open(LOGO_PATH).convert("RGBA")

    logo_image.thumbnail((85, 85))

    logo_photo = ImageTk.PhotoImage(
        logo_image,
        master=root
    )
else:
    print("Logo file not found:", LOGO_PATH)

# =====================================
# 8. HEADER WITH LOGO
# =====================================

# Header
header = tk.Frame(
    root,
    bg=NAVY,
    height=125
)

header.pack(fill="x")
header.pack_propagate(False)

# Logo and heading
header_content = tk.Frame(
    header,
    bg=NAVY
)

header_content.pack(expand=True)

if logo_photo:

    logo_label = tk.Label(
        header_content,
        image=logo_photo,
        bg=NAVY
    )

    logo_label.pack(side="left", padx=12)

title_frame = tk.Frame(
    header_content,
    bg=NAVY
)

title_frame.pack(side="left")

tk.Label(
    title_frame,
    text="ANIMAL IDENTIFICATION",
    font=("Arial", 23, "bold"),
    bg=NAVY,
    fg=WHITE
).pack()

tk.Label(
    title_frame,
    text="MobileNetV2 Animal Recognition System",
    font=("Arial", 11),
    bg=NAVY,
    fg="#DCE8F5"
).pack()
# =====================================
# 9. MAIN CONTENT
# =====================================

main = tk.Frame(root, bg=BG)

main.pack(
    fill="both",
    expand=True,
    padx=35,
    pady=20
)

tk.Label(
    main,
    text="Upload Animal Image",
    font=("Arial", 17, "bold"),
    bg=BG,
    fg=WHITE
).pack(anchor="w", pady=(0, 12))


# Preview card

preview_card = tk.Frame(
    main,
    bg=WHITE,
    highlightbackground="#D5DFEA",
    highlightthickness=1
)

preview_card.pack(fill="x")

image_label = tk.Label(
    preview_card,
    text="Select an animal image",
    font=("Arial", 14),
    bg=WHITE,
    fg=GRAY,
    width=40,
    height=12
)

image_label.pack(padx=10, pady=10)

filename_label = tk.Label(
    preview_card,
    text="No image selected",
    font=("Arial", 9),
    bg=WHITE,
    fg=GRAY
)

filename_label.pack(pady=(0, 10))


# =====================================
# 10. BUTTONS
# =====================================

button_frame = tk.Frame(main, bg=BG)

button_frame.pack(pady=18)

tk.Button(
    button_frame,
    text="Select Image",
    command=select_image,
    font=("Arial", 12, "bold"),
    bg=BLUE,
    fg=WHITE,
    relief="flat",
    padx=22,
    pady=12,
    cursor="hand2"
).pack(side="left", padx=8)

tk.Button(
    button_frame,
    text="Identify Animal",
    command=identify_animal,
    font=("Arial", 12, "bold"),
    bg=GREEN,
    fg=WHITE,
    relief="flat",
    padx=22,
    pady=12,
    cursor="hand2"
).pack(side="left", padx=8)

tk.Button(
    button_frame,
    text="Reset",
    command=reset_image,
    font=("Arial", 12),
    bg="#F9FDFF",
    fg=DARK,
    relief="flat",
    padx=18,
    pady=12,
    cursor="hand2"
).pack(side="left", padx=8)


# =====================================
# 11. RESULT CARD
# =====================================

result_card = tk.Frame(
    main,
    bg=WHITE,
    highlightbackground="#D5DFEA",
    highlightthickness=1
)

result_card.pack(fill="x", pady=8)

tk.Label(
    result_card,
    text="PREDICTION RESULT",
    font=("Arial", 12, "bold"),
    bg=WHITE,
    fg=NAVY
).pack(pady=(15, 5))

result_label = tk.Label(
    result_card,
    text="Your result will appear here",
    font=("Arial", 21, "bold"),
    bg=WHITE,
    fg=GRAY
)

result_label.pack(pady=(5, 5))

confidence_label = tk.Label(
    result_card,
    text="",
    font=("Arial", 12, "bold"),
    bg=WHITE,
    fg=BLUE
)

confidence_label.pack(pady=(0, 18))


# =====================================
# 12. FOOTER
# =====================================

status_label = tk.Label(
    root,
    text="Ready to identify an animal",
    font=("Arial", 9),
    bg="#DCE6F1",
    fg=DARK,
    pady=10
)

status_label.pack(fill="x", side="bottom")


# =====================================
# 13. RUN GUI
# =====================================

root.mainloop()
