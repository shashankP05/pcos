import os
import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder
from Performance import plot


def load_images(folder):
    images, labels = [], []
    for subfolder in os.listdir(folder):
        subfolder_path = os.path.join(folder, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img = cv2.imread(os.path.join(subfolder_path, filename), cv2.IMREAD_GRAYSCALE)
                    if img is not None and img.size > 0:
                        img = cv2.resize(img, (256, 256))
                        images.append(img)
                        labels.append(subfolder)
    return images, labels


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
    filtered = fshift * gf
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered)))
    return cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


if __name__ == "__main__":
    savefolder1 = 'Features1'
    savefolder2 = 'Result3'
    os.makedirs(savefolder2, exist_ok=True)

    # Step 1: Load original unseen images
    print('Loading images from data/test/ ...')
    images, labels = load_images('data/test')
    print(f'Loaded {len(images)} images')

    # Step 2: Preprocess (same Gaussian filter as training)
    print('Preprocessing...')
    preprocessed = np.array([preprocess(img) / 255.0 for img in images])
    preprocessed = np.expand_dims(preprocessed, axis=-1)

    # Step 3: Extract features using saved Features1/CA_Res2Net.h5
    from CA_Res2Net import build_res2net_attention_model_load
    print('Extracting features using Features1/CA_Res2Net.h5 ...')
    res2net = build_res2net_attention_model_load(savefolder1)
    features = res2net.predict(preprocessed, verbose=1)
    print(f'Features shape: {features.shape}')

    # Step 4: Select features using saved Features1/selected_features.npy
    selected = np.load(f'{savefolder1}/selected_features.npy')
    indices = np.argsort(selected)[:len(selected)]
    features_selected = features[:, indices]
    features_selected = np.expand_dims(features_selected, axis=-1)
    print(f'Selected features shape: {features_selected.shape}')

    # Step 5: Encode labels
    y_test = LabelEncoder().fit_transform(labels)

    # Step 6: Run all 6 models
    from CA_CNet_EffNet import Test
    from Existing import Test1, Test2, Test3, Test4, Test5

    print('\nRunning all models...')
    pred  = Test(features_selected, savefolder1).flatten()
    pred1 = Test1(features_selected, savefolder1).flatten()
    pred2 = Test2(features_selected, savefolder1).flatten()
    pred3 = Test3(features_selected, savefolder1).flatten()
    pred4 = Test4(features_selected, savefolder1).flatten()
    pred5 = Test5(features_selected, savefolder1).flatten()

    # Step 7: Generate results and charts to Result3/
    print(f'\nGenerating results to {savefolder2}/ ...')
    plot(y_test, pred, pred1, pred2, pred3, pred4, pred5, savefolder1, savefolder2)
