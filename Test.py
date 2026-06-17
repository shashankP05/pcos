import os
import cv2
import numpy as np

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
    # Load grayscale image
    rows, cols = image.shape
    
    # Perform FFT and shift the zero frequency to the center
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    
    # Create Gaussian Low-Pass Filter
    cutoff = 500
    gaussian_filter = gaussian_low_pass_filter((rows, cols), cutoff)
    
    # Apply filter in frequency domain
    filtered_shift = fshift * gaussian_filter
    
    # Inverse FFT
    f_ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    
    # Normalize for display
    gaussian_filter_display = (gaussian_filter * 255).astype(np.uint8)
    img_back_display = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return img_back_display



file_path ='data/train/infected/img_0_53.jpg'

image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)  # Read image
image =cv2.resize(image,(256,256))
cv2.imshow('original_images',image)

processed = Gaussian_low_pass_filter(image)

cv2.imshow('pre_processed_images',processed)

pre_processed =processed/255


pre_processed = np.expand_dims(pre_processed, axis=-1)   

pre_processed = np.expand_dims(pre_processed, axis=0)   
    
    
from CA_Res2Net import build_res2net_attention_model_load
model = build_res2net_attention_model_load('Features1')

Extrack_Features =model.predict(pre_processed)   
  
    
selected_features = np.load('Features1/selected_features.npy')
selected_columns_indices1 = np.argsort(selected_features)[:len(selected_features)]
selected_features1 = Extrack_Features[:, selected_columns_indices1]

selected_features1 = np.expand_dims(selected_features1, axis=-1)     
   
    
from CA_CNet_EffNet import Test
pred = Test(selected_features1,'Features1')[0][0]


label_mapping = {0: 'Infected', 1: 'Not Infected'}
mapped_predictions = label_mapping[pred]


print('Polycystic Ovary Syndrome Detection:',mapped_predictions)





  
    