import os
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
from PIL import Image, ImageTk, ImageOps, ImageDraw
from torchvision import models, transforms

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DARK, GREEN, BG, WHITE = "#06452F", "#12A150", "#EEF2F0", "#FFFFFF"
NAMES = {"cane": "Dog", "cavallo": "Horse", "elefante": "Elephant",
         "farfalla": "Butterfly", "gallina": "Chicken", "gatto": "Cat",
         "mucca": "Cow", "pecora": "Sheep", "ragno": "Spider",
         "scoiattolo": "Squirrel"}

# ---------- Model ----------
ck = torch.load(os.path.join(BASE, "models", "mobilenet_animal.pth"),
                map_location="cpu", weights_only=True)
model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(model.last_channel, len(ck["class_names"]))
model.load_state_dict(ck["model_state_dict"])
model.eval()
prepare = transforms.Compose([
    transforms.Resize((ck["image_size"], ck["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# ---------- Window ----------
# Sharp text on Windows screens that use 125% or 150% scaling
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except (ImportError, AttributeError, OSError):
    pass

root = tk.Tk()
S = root.winfo_fpixels("1i") / 96  # screen scale: 1.0, 1.25, 1.5 ...


def px(value):
    return int(value * S)

root.title("Animal Identification System")
root.geometry(f"{px(1200)}x{px(640)}")
try:
    root.state("zoomed")  # open maximized on Windows
except tk.TclError:
    pass
root.configure(bg=BG)

side = tk.Frame(root, bg=DARK, width=px(220))
side.pack(side="left", fill="y")
side.pack_propagate(False)
images = {}  # keeps pictures from being deleted by Python
logo = tk.Canvas(side, width=px(90), height=px(90), bg=DARK, highlightthickness=0)
logo.pack(pady=(14, 4))
logo.create_oval(4, 4, 86, 86, outline=WHITE, width=3)
logo.create_text(45, 45, text="🐾", fill=WHITE, font=("Segoe UI Symbol", 34))
logo.scale("all", 0, 0, S, S)
tk.Label(side, text="Animal\nIdentification\nSystem", bg=DARK, fg=WHITE,
         font=("Arial", 14, "bold")).pack(pady=(0, 10))
tk.Label(side, text="Identify • Learn • Conserve", bg=DARK, fg=WHITE,
         font=("Arial", 10, "italic")).pack(side="bottom", pady=12)

header = tk.Canvas(root, height=px(78), bg="#DDE9E0", highlightthickness=0)
header.pack(fill="x")


def draw_header(event):
    header.delete("all")
    header.create_text(event.width // 2, px(28), text="Animal Identification System",
                       fill=DARK, font=("Arial", 23, "bold"))
    header.create_text(event.width // 2, px(60), text="AI-Powered Animal Recognition",
                       fill=DARK, font=("Arial", 12, "italic"))
    header.create_text(event.width - px(100), px(45), text="🌳 🐘 🦒 🦌", fill="#3F7A57",
                       font=("Segoe UI Symbol", 22))


header.bind("<Configure>", draw_header)
content = tk.Frame(root, bg=BG)
content.pack(fill="both", expand=True, padx=15, pady=12)


def clear():
    for widget in content.winfo_children():
        widget.destroy()


def card(title, parent=None):
    box = tk.Frame(parent or content, bg=WHITE)
    tk.Label(box, text=title, bg=DARK, fg=WHITE, anchor="w", padx=12, pady=6,
             font=("Arial", 13, "bold")).pack(fill="x")
    return box


def picture(parent, path, size, key):
    img = ImageOps.contain(Image.open(path).convert("RGB"), size)
    images[key] = ImageTk.PhotoImage(img)
    parent.config(image=images[key], text="")


def button(parent, text, command, color=GREEN):
    return tk.Button(parent, text=text, command=command, bg=color, fg=WHITE,
                     relief="flat", font=("Arial", 12, "bold"), padx=18, pady=7)


# ---------- Pages ----------
RECALL = [("Dog", 89), ("Horse", 86), ("Elephant", 86), ("Butterfly", 93),
          ("Chicken", 89), ("Cat", 78), ("Cow", 70), ("Sheep", 84),
          ("Spider", 96), ("Squirrel", 85)]


def circle(path, size=140):
    size = px(size)
    img = ImageOps.fit(Image.open(path).convert("RGB"), (size, size)).convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    img.putalpha(mask)
    ImageDraw.Draw(img).ellipse((1, 1, size - 2, size - 2), outline=GREEN, width=5)
    return ImageTk.PhotoImage(img)


def overview(parent):
    box = card("Project Overview", parent)
    box.pack(side="bottom", fill="x", pady=(10, 0))
    graph = tk.Canvas(box, width=px(600), height=px(170), bg=WHITE, highlightthickness=0)
    graph.pack(side="left", padx=10)
    graph.create_text(300, 12, text="MobileNetV2: Recall per Animal (test set)",
                      font=("Arial", 11, "bold"))
    colors = ["#1E88E5", "#F4661B", "#27A844", "#7B2CA8"]
    for i, (name, value) in enumerate(RECALL):
        x, top = 15 + i * 58, 148 - value * 1.1
        graph.create_rectangle(x, top, x + 40, 148, fill=colors[i % 4], width=0)
        graph.create_text(x + 20, top - 8, text=f"{value}%", font=("Arial", 9, "bold"))
        graph.create_text(x + 20, 160, text=name, font=("Arial", 8))
    graph.scale("all", 0, 0, S, S)
    items = ["MobileNetV2 Training & Evaluation", "Model Comparison & Tuning",
             "GUI Application", "Dataset Analysis & Charts", "Testing & Reports"]
    tk.Label(box, text="\n".join("✅  " + item for item in items), bg=WHITE,
             fg=DARK, justify="left", font=("Arial", 11)).pack(side="left", padx=20)


def home():
    clear()
    overview(content)
    left, right = card("Upload Image"), card("Prediction Result")
    left.pack(side="left", fill="both", expand=True, padx=(0, 6))
    right.pack(side="left", fill="both", expand=True, padx=(6, 0))
    preview = tk.Label(left, text="Select an animal image", bg=WHITE, fg="gray")
    status = tk.Label(right, text="Choose an image to start", bg="#D8F0DD",
                      fg=DARK, font=("Arial", 12, "bold"), pady=10)
    status.pack(side="bottom", fill="x", padx=12, pady=10)
    thumb = tk.Label(right, text="🐾", bg=WHITE, fg=GREEN,
                     font=("Segoe UI Symbol", 50))
    thumb.pack(side="left", padx=25)
    info = tk.Frame(right, bg=WHITE)
    info.pack(side="left", expand=True)
    result = tk.Label(info, text="No result yet", bg=WHITE, fg=DARK,
                      font=("Arial", 24, "bold"))
    result.pack()
    score = tk.Label(info, bg=WHITE, fg=WHITE, font=("Arial", 13, "bold"),
                     padx=14, pady=5)
    score.pack(pady=8)

    def choose():
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        try:
            picture(preview, path, (px(380), px(210)), "preview")
            images["thumb"] = circle(path)
            thumb.config(image=images["thumb"], text="")
            x = prepare(Image.open(path).convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                conf, index = torch.softmax(model(x), dim=1).max(dim=1)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        percent = conf.item() * 100
        known = percent >= 80
        name = ck["class_names"][index.item()]
        result.config(text=NAMES.get(name, name) if known else "Unknown\nAnimal",
                      fg=DARK if known else "red")
        score.config(text=f"Confidence: {percent:.1f}%",
                     bg=GREEN if known else "red")
        status.config(text="✔  Animal identified successfully!" if known
                      else "The model is not confident enough.")

    button(left, "📂  Choose Image", choose).pack(side="bottom", pady=8)
    preview.pack(expand=True)


def analysis():
    clear()
    box = card("Dataset Analysis")
    box.pack(fill="both", expand=True)
    bar = tk.Frame(box, bg=WHITE)
    bar.pack(pady=8)
    chart = tk.Label(box, bg=WHITE)
    chart.pack(expand=True)
    files = ["Q1_animal_count", "Q2_dataset_balance", "Q3_file_size_comparison",
             "Q4_image_formats", "Q5_portrait_images"]

    def show(file):
        try:
            picture(chart, os.path.join(BASE, "charts", file + ".png"),
                    (px(780), px(380)), "chart")
        except OSError as error:
            messagebox.showerror("Chart missing", str(error))

    for number, file in enumerate(files, 1):
        button(bar, f"Q{number}", lambda f=file: show(f)).pack(side="left", padx=5)
    show(files[0])


def text_page(title, lines):
    clear()
    box = card(title)
    box.pack(fill="both", expand=True)
    tk.Label(box, text="\n\n".join(lines), bg=WHITE, fg=DARK, justify="left",
             font=("Arial", 15)).pack(anchor="w", padx=30, pady=30)


menu = [
    ("🏠  Home", home),
    ("📊  Dataset Analysis", analysis),
    ("⚙  Model Info", lambda: text_page("Model Info", [
        "Model: MobileNetV2 (transfer learning)", "Test accuracy: 87.47%",
        "Macro F1: 86.4%", "Test images: 5,236", "Animal categories: 10"])),
    ("ℹ  About", lambda: text_page("About", [
        "Programming for AI semester project",
        "Wajeeha Khaliq (0364)", "Amina Noreen (0327)",
        "Dataset: Animals-10 (26,179 images)"])),
    ("⏻  Exit", root.destroy)]

buttons = []


def open_page(index, action):
    for number, item in enumerate(buttons):
        item.config(bg=GREEN if number == index else DARK)
    action()


for i, (label, action) in enumerate(menu):
    item = tk.Button(side, text=label, bg=DARK, fg=WHITE, activebackground=GREEN,
                     relief="flat", anchor="w", padx=14, pady=5,
                     font=("Arial", 11, "bold"),
                     command=lambda n=i, a=action: open_page(n, a))
    item.pack(fill="x", padx=10, pady=1)
    buttons.append(item)

open_page(0, home)
root.mainloop()