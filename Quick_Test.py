import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk
from CA_Res2Net import build_res2net_attention_model_load
from CA_CNet_EffNet import Test

print("Loading model...")
res2net = build_res2net_attention_model_load('Features1')
selected_features = np.load('Features1/selected_features.npy')
print("Model ready.")

def gaussian_low_pass_filter(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    x = np.linspace(0, cols, cols)
    y = np.linspace(0, rows, rows)
    x, y = np.meshgrid(x, y)
    d = np.sqrt((x - ccol)**2 + (y - crow)**2)
    return np.exp(-(d**2) / (2 * (cutoff**2)))

def preprocess(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    gf = gaussian_low_pass_filter(image.shape, 500)
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * gf)))
    return cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def select_and_predict():
    path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
    )
    if not path:
        return

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        result_label.config(text="Error: Could not read image.", fg="red")
        return

    img = cv2.resize(img, (256, 256))
    result_label.config(text="Processing...", fg="blue")
    root.update()

    # Show original
    tk_img = ImageTk.PhotoImage(Image.fromarray(img).resize((120, 120)))
    original_label.config(image=tk_img)
    original_label.image = tk_img

    # Preprocess and show
    processed = preprocess(img)
    tk_proc = ImageTk.PhotoImage(Image.fromarray(processed).resize((120, 120)))
    preprocessed_label.config(image=tk_proc)
    preprocessed_label.image = tk_proc

    # Feature extraction
    inp = np.expand_dims(np.expand_dims(processed / 255.0, axis=-1), axis=0)
    features = res2net.predict(inp, verbose=0)

    # Feature selection
    indices = np.argsort(selected_features)[:len(selected_features)]
    features_selected = np.expand_dims(features[:, indices], axis=-1)

    # Predict
    pred = Test(features_selected, 'Features1')[0][0]
    label_map = {0: 'INFECTED (PCOS Detected)', 1: 'NOT INFECTED (No PCOS)'}
    color_map = {0: 'red', 1: 'green'}
    result_label.config(text=f'Result: {label_map[pred]}', fg=color_map[pred])


root = Tk()
root.title("PCOS Quick Test")
root.geometry("400x320")
root.resizable(False, False)

# Title
Label(root, text="PCOS Detection System", font=("Arial", 13, "bold")).pack(pady=5)

# Button at top so it's always visible
Button(root, text="Select Image & Predict", command=select_and_predict,
       font=("Arial", 11, "bold"), bg="#2196F3", fg="white",
       padx=10, pady=6).pack(pady=5)

# Result label
result_label = Label(root, text="Select an image to begin",
                     font=("Arial", 11, "bold"), fg="gray")
result_label.pack(pady=5)

# Images side by side below
image_frame = Frame(root)
image_frame.pack(pady=5)

Label(image_frame, text="Original", font=("Arial", 9)).grid(row=0, column=0, padx=10)
Label(image_frame, text="Preprocessed", font=("Arial", 9)).grid(row=0, column=1, padx=10)

original_label = Label(image_frame, bg="lightgray", width=120, height=120)
original_label.grid(row=1, column=0, padx=10)

preprocessed_label = Label(image_frame, bg="lightgray", width=120, height=120)
preprocessed_label.grid(row=1, column=1, padx=10)

root.mainloop()
