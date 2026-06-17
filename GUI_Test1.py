import os
import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk
from CA_Res2Net import build_res2net_attention_model_load
from CA_CNet_EffNet import Test

# Load models once
model = build_res2net_attention_model_load('Features1')

# Global variables to store images and data
selected_image_path = 'train'
original_image = None
pre_processed_image = None
features = None
selected_features1 = None

def gaussian_low_pass_filter(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    x = np.linspace(0, cols, cols)
    y = np.linspace(0, rows, rows)
    x, y = np.meshgrid(x, y)
    d = np.sqrt((x - ccol)**2 + (y - crow)**2)
    gaussian_filter = np.exp(-(d**2) / (2 * (cutoff**2)))
    return gaussian_filter

def Gaussian_low_pass_filter(image):
    rows, cols = image.shape
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    cutoff = 500
    gaussian_filter = gaussian_low_pass_filter((rows, cols), cutoff)
    filtered_shift = fshift * gaussian_filter
    f_ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    img_back_display = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img_back_display

def select_image():
    global selected_image_path, original_image
    selected_image_path = filedialog.askopenfilename()
    if selected_image_path:
        img = cv2.imread(selected_image_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (256, 256))
        original_image = img
        display_image(img, original_label)

def preprocess_image():
    global original_image, pre_processed_image
    if original_image is None:
        return
    processed = Gaussian_low_pass_filter(original_image)
    pre_processed_image = processed
    display_image(processed, preprocessed_label)

def extract_features():
    global pre_processed_image, features
    if pre_processed_image is None:
        return
    pre_processed_norm = pre_processed_image / 255
    pre_processed_norm = np.expand_dims(pre_processed_norm, axis=-1)
    pre_processed_norm = np.expand_dims(pre_processed_norm, axis=0)
    features = model.predict(pre_processed_norm)
    print("Features extracted.")

def feature_selection():
    global features, selected_features1
    if features is None:
        return
    selected_features = np.load('Features1/selected_features.npy')
    selected_columns_indices1 = np.argsort(selected_features)[:len(selected_features)]
    selected_features1 = features[:, selected_columns_indices1]
    selected_features1 = np.expand_dims(selected_features1, axis=-1)
    print("Feature selection done.")

def predict_class():
    global selected_features1
    if selected_features1 is None:
        return
    pred = Test(selected_features1,'Features1')[0][0]
    label_mapping = {0: 'Infected', 1: 'Not Infected'}
    result = label_mapping[pred]
    result_label.config(text=f'Prediction: {result}')

def display_image(img_array, label_widget):
    img_pil = Image.fromarray(img_array)
    img_pil = img_pil.resize((256, 256))
    img_tk = ImageTk.PhotoImage(img_pil)
    label_widget.config(image=img_tk)
    label_widget.image = img_tk

# Set up GUI
root = Tk()
root.title("PCOS Detection System")

# Frames
top_frame = Frame(root)
top_frame.pack()

bottom_frame = Frame(root)
bottom_frame.pack()

# Labels for images
original_label = Label(top_frame)
original_label.grid(row=0, column=0, padx=10, pady=10)

preprocessed_label = Label(top_frame)
preprocessed_label.grid(row=0, column=1, padx=10, pady=10)

# Buttons
select_button = Button(bottom_frame, text="Select Image", command=select_image)
select_button.grid(row=0, column=0, padx=5, pady=5)

preprocess_button = Button(bottom_frame, text="Preprocess Image", command=preprocess_image)
preprocess_button.grid(row=0, column=1, padx=5, pady=5)

extract_button = Button(bottom_frame, text="Extract Features", command=extract_features)
extract_button.grid(row=0, column=2, padx=5, pady=5)

select_feature_button = Button(bottom_frame, text="Select Features", command=feature_selection)
select_feature_button.grid(row=0, column=3, padx=5, pady=5)

predict_button = Button(bottom_frame, text="Predict", command=predict_class)
predict_button.grid(row=0, column=4, padx=5, pady=5)

# Prediction Result
result_label = Label(bottom_frame, text="Prediction: ")
result_label.grid(row=1, column=0, columnspan=5, pady=10)

# Run
root.mainloop()
