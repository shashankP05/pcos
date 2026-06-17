import os
import cv2
import numpy as np


def Train(savefolder ,folder):

    "----------------------- Read Original images and labels  ---------------------------"
    
    
    # Path to the main folder
    def image1(main_folder):
        # List to store images
        original_images = []
        labels =[]
        # Iterate through subfolders
        for subfolder in os.listdir(main_folder):
            subfolder_path = os.path.join(main_folder, subfolder)
            if os.path.isdir(subfolder_path):  # Check if it's a folder
                for filename in os.listdir(subfolder_path):
                    file_path = os.path.join(subfolder_path, filename)
                    # Check if the file is an image
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)  # Read image
                        image =cv2.resize(image,(256,256))
                        if image is not None:
                            original_images.append(image)
                            labels.append(subfolder_path.split('\\')[-1])
        return original_images ,labels
    
    
    def image2(main_folder):
        original_images = []
        labels = []
        for subfolder in os.listdir(main_folder):
            subfolder_path = os.path.join(main_folder, subfolder)
            if os.path.isdir(subfolder_path):
                image_count = 0  # Counter for images in each subfolder
                for filename in os.listdir(subfolder_path):
                    if image_count >= 2500:
                        break  # Stop after 500 images
                    file_path = os.path.join(subfolder_path, filename)
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                        img = cv2.resize(img, (256, 256))
                        if img is not None:
                            original_images.append(img)
                            labels.append(subfolder_path.split('\\')[-1])
                            image_count += 1  # Increment image counter
        return original_images, labels
    
    
    main_folder =f'{folder}'
    if  main_folder == 'PCOS':
        original_images ,labels  = image2(main_folder)
    else:
        original_images ,labels  = image1(main_folder)
        
    print(f"\nTotal images loaded: {len(original_images)}")
    
    
    
    "---------- Pre-processing using the Gaussian low pass filter  ---------------"
    
    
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
    
    
    pre_processed = []
    for image in original_images:
        processed = Gaussian_low_pass_filter(image)
        processed =processed/255
        pre_processed.append(processed)
        
    pre_processed =np.array(pre_processed)  
    pre_processed = np.expand_dims(pre_processed, axis=-1)   
    
    
    from sklearn.preprocessing import LabelEncoder
    # Create the encoder
    encoder = LabelEncoder()
    # Fit and transform the labels
    encoded_labels = encoder.fit_transform(labels)
    
    
    "-------- Features are extracted using the Convolutional Attention-based Res2Net  --------------"
    
    
    input_shape =pre_processed[0].shape
    from CA_Res2Net import build_res2net_attention_model
    model = build_res2net_attention_model(input_shape)
    # model.save(f'{savefolder}/CA_Res2Net.h5')
    
    from CA_Res2Net import build_res2net_attention_model_load
    model = build_res2net_attention_model_load()
    
    Extrack_Features =model.predict(pre_processed)
     
    
    "-------- features are selected using the Genetic Fused Sine Chaos Dung Beetle Optimization  --------------"
    
    
    from GFSDBO import sc_dbo_ga
    selected_features = sc_dbo_ga(Extrack_Features, encoded_labels)
    # np.save(f'{savefolder}/selected_features.npy', selected_features)
    
    selected_features = np.load(f'{savefolder}/selected_features.npy')
    selected_columns_indices1 = np.argsort(selected_features)[:len(selected_features)]
    selected_features1 = Extrack_Features[:, selected_columns_indices1]
    
    selected_features1 = np.expand_dims(selected_features1, axis=-1) 
    
    
    
    "-------- train_test_split  --------------"
    
    
    from sklearn.model_selection import train_test_split
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(selected_features1, encoded_labels, test_size=0.2, random_state=42)
    
    # np.save(f'{savefolder}/X_train.npy', X_train)
    # np.save(f'{savefolder}/X_test.npy', X_test)
    # np.save(f'{savefolder}/y_train.npy', y_train)
    # np.save(f'{savefolder}/y_test.npy', y_test)
    
    import numpy as np
    
    X_train = np.load(f'{savefolder}/X_train.npy')
    X_test = np.load(f'{savefolder}/X_test.npy')
    y_train = np.load(f'{savefolder}/y_train.npy')
    y_test = np.load(f'{savefolder}/y_test.npy')
    
    
    
    "-------- Classification using the Coordinate attention based CapsuleNet-assisted EfficientNetB2  --------------"
    
    
    from CA_CNet_EffNet import Train
    Model = Train(X_train,y_train,X_test,y_test)
    
    # Model.save(f'{savefolder}/CA_CNet_EffNet_proposed.h5')
    
    
    
    "--- Existing models(Dilated_CNN_Attention_BiLSTM, Attention_based_BiLSTM, CNN_BiLSTM, CNN_AGRU, TCN) -----"
    
    
    from Existing import Train1
    Model1 = Train1(X_train,y_train,X_test,y_test)
    
    # Model1.save(f'{savefolder}/Dilated_CNN_Attention_BiLSTM.h5')
    
    
    from Existing import Train2
    Model2 = Train2(X_train,y_train,X_test,y_test)
    
    # Model2.save(f'{savefolder}/Attention_based_BiLSTM.h5')
    
    
    from Existing import Train3
    Model3 = Train3(X_train,y_train,X_test,y_test)
    
    # Model3.save(f'{savefolder}/CNN_BiLSTM.h5')
    
    
    from Existing import Train4
    Model4 = Train4(X_train,y_train,X_test,y_test)
    
    # Model4.save(f'{savefolder}/CNN_AGRU.h5')
    
    
    from Existing import Train5
    Model5 = Train5(X_train,y_train,X_test,y_test)
    
    # Model5.save(f'{savefolder}/TCN.h5')


if __name__ == "__main__":
    Train('Features1','Augumentation')
    Train('Features2','PCOS')


#%%%


# import numpy as np

# X_train = np.load(f'Features1/X_train.npy',mmap_mode='r')
# X_test = np.load(f'Features1/X_test.npy',mmap_mode='r')
# y_train = np.load(f'Features1/y_train.npy',mmap_mode='r')
# y_test = np.load(f'Features1/y_test.npy',mmap_mode='r')



# #%%

# import numpy as np

# X_train = np.load(f'Features2/X_train.npy',mmap_mode='r')
# X_test = np.load(f'Features2/X_test.npy',mmap_mode='r')
# y_train = np.load(f'Features2/y_train.npy',mmap_mode='r')
# y_test = np.load(f'Features2/y_test.npy',mmap_mode='r')















