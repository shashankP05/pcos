# PCOS Ultrasound Image Classification System

## Project Overview

This project implements a **Polycystic Ovary Syndrome (PCOS) detection system** using ultrasound images. It classifies images as **Infected (PCOS)** or **Not Infected** using a deep learning pipeline that combines:

1. **Image Preprocessing**: Gaussian low-pass filtering in the frequency domain.
2. **Feature Extraction**: Convolutional Attention-based Res2Net (CA_Res2Net).
3. **Feature Selection**: Genetic Fused Sine Chaos Dung Beetle Optimization (GFSDBO).
4. **Classification**: 
   - **Proposed Model**: Coordinate Attention CapsuleNet-assisted EfficientNetB2 (CA_CNet_EffNet).
   - **Baseline Models**: Dilated CNN + Attention + BiLSTM, Attention-based BiLSTM, CNN-BiLSTM, CNN-AGRU, TCN.
5. **Evaluation**: Performance metrics, confusion matrices, and radial comparison charts.

---

## Folder Structure

### Data Folders

| Folder | Purpose | Usage |
|--------|---------|-------|
| **`Augumentation/`** | Augmented training images (class-balanced via flipping/rotation). Subdirs: `infected/`, `notinfected/` | Used by `Features1` pipeline in `Main_Train.py` |
| **`PCOS/`** | Original PCOS dataset images. Subdirs: `infected/`, `noninfected/` | Used by `Features2` pipeline in `Main_Train.py` (capped at 2500 images per class) |
| **`data/`** | Raw dataset structure. Contains `train/` and `test/` with class subdirs | Reference for demo scripts like `Test.py` |

### Artifact Folders

| Folder | Purpose | Contents |
|--------|---------|----------|
| **`Features1/`** | Saved artifacts for augmented pipeline (Augumentation dataset) | Trained models (`*.h5`), feature arrays (`X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`), `selected_features.npy`, prediction array `pred.npy`, training history pickles |
| **`Features2/`** | Saved artifacts for original pipeline (PCOS dataset) | Same structure as `Features1` but for PCOS data |
| **`Result1/`** | Performance reports and visualizations for `Features1` pipeline | `confusion.png`, `Accuracy.png`, `precision.png`, `recall.png`, `f1_score.png`, `MAE.png`, `MSE.png`, `RMSE.png`, `Specificity.png`, `AUC_curve.jpg`, `Train.png`, `Train_Loss.png`, `Test_Accuracy.png`, `Test_Loss.png` |
| **`Result2/`** | Performance reports and visualizations for `Features2` pipeline | Same as `Result1` but for PCOS experiments |

---

## File-Level Flow and Usage

### Entry Scripts (Main Runners)

#### **`Main_Train.py`**
- **Purpose**: Full training pipeline for both datasets.
- **What it does**:
  1. Loads images from `Augumentation/` (for Features1) or `PCOS/` (for Features2).
  2. Applies Gaussian low-pass filtering (frequency domain preprocessing).
  3. Extracts features using pre-trained `CA_Res2Net` model.
  4. Selects features using GFSDBO optimizer.
  5. Splits data into train/test (80/20).
  6. Trains the proposed `CA_CNet_EffNet` model and 5 baseline models on the selected features.
  7. Saves models (`.h5` files) and arrays (`X_train.npy`, etc.) to `Features1/` or `Features2/`.
- **Entry point**: `if __name__ == "__main__": Train('Features1','Augumentation'); Train('Features2','PCOS')`
- **Note**: Currently loads pre-computed `.npy` files from disk rather than recomputing them (see lines ~155–160).

#### **`Main_Test.py`**
- **Purpose**: Generate performance evaluation and comparison report.
- **What it does**:
  1. Loads test data arrays from `Features1/X_test.npy`, `Features1/y_test.npy`.
  2. Calls each model's `Test` function to get predictions.
  3. Calls `Performance.plot()` to compute metrics and generate visualizations.
  4. Outputs results to `Result1/` (or `Result2/` if called with `Features2`).
- **Entry point**: `if __name__ == "__main__": Testing('Features1','Result1')`
- **Output**: Prints accuracy, recall, precision, F1, RMSE, MAE, MSE, specificity to console; saves PNG charts to `Result1/`.

#### **`GUI_Test1.py`**
- **Purpose**: Interactive GUI for single-image prediction using the augmented pipeline.
- **What it does**:
  1. Loads the Res2Net feature extractor from `Features1/CA_Res2Net.h5`.
  2. Opens Tkinter window with buttons: Select Image → Preprocess → Extract Features → Select Features → Predict.
  3. User selects an image, runs it through the pipeline, and gets a prediction (0 = Infected, 1 = Not Infected).
- **Dependencies**: `Features1/CA_Res2Net.h5`, `Features1/selected_features.npy`, `Features1/CA_CNet_EffNet_proposed.h5`.

#### **`GUI_Test2.py`**
- **Purpose**: Interactive GUI for single-image prediction using the PCOS pipeline.
- **What it does**: Identical to `GUI_Test1.py` but uses `Features2/` artifacts.
- **Dependencies**: `Features2/CA_Res2Net.h5`, `Features2/selected_features.npy`, `Features2/CA_CNet_EffNet_proposed.h5`.

#### **`Test.py`**
- **Purpose**: Single demo script to classify a hardcoded test image.
- **What it does**:
  1. Loads a single image from `data/train/infected/img_0_53.jpg` (hardcoded path).
  2. Preprocesses it (Gaussian low-pass filter).
  3. Extracts features using `CA_Res2Net` from `Features1/`.
  4. Selects features using `Features1/selected_features.npy`.
  5. Runs inference using the proposed model.
  6. Prints the predicted label (Infected or Not Infected).
- **Note**: Paths are hardcoded; modify to test other images.

---

### Utility Scripts

#### **`Augumentation.py`**
- **Purpose**: Class-balancing image augmentation.
- **What it does**:
  1. Reads images from a `train` folder (expects subfolders for each class).
  2. Finds the class with fewer images.
  3. Applies augmentations (horizontal flip, vertical flip, 20° rotation) to balance image counts.
  4. Saves augmented images to the `train` folder with names like `aug_<index>_<original_name>`.
- **How to run**: Ensure a `train` folder with subdirs (`infected/`, `notinfected/`) exists in the current working directory, then `python Augumentation.py`.
- **Note**: This is **not** called by `Main_Train.py`; it's a standalone preprocessing step.

#### **`Performance.py`**
- **Purpose**: Compute metrics and generate visualizations for model comparison.
- **Key function**: `plot(y_test, pred, pred1, pred2, pred3, pred4, pred5, savefolder1, savefolder2)`
- **What it does**:
  1. Loads `pred.npy` from `savefolder1` (Features1/Features2).
  2. Expects `pred.npy` columns: [y_test, proposed_pred, baseline1_pred, baseline2_pred, baseline3_pred, baseline4_pred, baseline5_pred].
  3. Computes per-model metrics: Accuracy, Recall, Precision, F1, RMSE, MAE, MSE, Specificity.
  4. Generates confusion matrix and radial bar charts for comparison.
  5. Saves all charts to `savefolder2` (Result1/Result2).
- **Called by**: `Main_Test.py`.

---

### Model Definition Scripts

#### **`CA_Res2Net.py`**
- **Purpose**: Define and load the Convolutional Attention-based Res2Net feature extractor.
- **Key functions**:
  - `build_res2net_attention_model(input_shape, ...)`: Build the model architecture from scratch.
  - `build_res2net_attention_model_load(savefolder)`: Load pre-trained model from `{savefolder}/CA_Res2Net.h5`.
- **Used by**: `Main_Train.py` (feature extraction), `GUI_Test1.py`, `GUI_Test2.py`, `Test.py`.
- **Custom layers**: `ConvAttention`, `Res2NetBlock`.

#### **`CA_CNet_EffNet.py`**
- **Purpose**: Define the proposed Coordinate Attention CapsuleNet-assisted EfficientNetB2 classifier.
- **Key functions**:
  - `Train(X_train, y_train, X_test, y_test)`: Build and train the model on feature vectors.
  - `Test(X_test, savefolder1)`: Load pre-trained model and run inference.
- **Used by**: `Main_Train.py` (training), `Main_Test.py` (testing), `GUI_Test1.py`/`GUI_Test2.py` (prediction).
- **Custom layers**: `CoordinateAttention1D`, `CapsuleLayer`.
- **Note**: This model takes **1D feature vectors** (not raw images) after feature extraction and selection.

#### **`Existing.py`**
- **Purpose**: Define 5 baseline deep learning models for comparison.
- **Models**:
  1. `Train1` / `Test1`: Dilated CNN + Attention + BiLSTM.
  2. `Train2` / `Test2`: Attention-based BiLSTM.
  3. `Train3` / `Test3`: CNN-BiLSTM.
  4. `Train4` / `Test4`: CNN-AGRU (with custom attention layer).
  5. `Train5` / `Test5`: Temporal Convolutional Network (TCN).
- **Custom layers**: `Attention`, `AttentionLayer`, `TCNBlock`.
- **Used by**: `Main_Train.py` (training all 5 baselines), `Main_Test.py` (inference for all 5).

#### **`GFSDBO.py`**
- **Purpose**: Implement the Genetic Fused Sine Chaos Dung Beetle Optimization (SC-DBO + GA) hybrid feature selection algorithm.
- **Key function**: `sc_dbo_ga(X, y, num_agents=50, max_iter=10)`
  - Takes feature matrix `X` and labels `y`.
  - Uses chaotic initialization, dung beetle behaviors, and genetic operators (crossover, mutation).
  - Returns indices of selected features.
- **Used by**: `Main_Train.py` to reduce feature dimensionality before classification.

---

## Data Artifacts Explained

### `.npy` Files (NumPy Arrays)

| File | Shape | Purpose |
|------|-------|---------|
| `X_train.npy` | (num_train_samples, num_features, 1) | Selected features for training (after feature extraction & selection) |
| `X_test.npy` | (num_test_samples, num_features, 1) | Selected features for testing |
| `y_train.npy` | (num_train_samples,) | Training labels (0 = Infected, 1 = Not Infected) |
| `y_test.npy` | (num_test_samples,) | Test labels |
| `selected_features.npy` | (num_features,) | Feature importance scores from GFSDBO (used to select top features) |
| `pred.npy` | (num_test_samples, 7) | Stacked predictions from all 6 models + ground truth: [y_test, proposed, baseline1, baseline2, baseline3, baseline4, baseline5] |

### `.h5` Files (Keras Model Weights)

| File | Purpose |
|------|---------|
| `CA_Res2Net.h5` | Pre-trained feature extractor (2D → 1D features) |
| `CA_CNet_EffNet_proposed.h5` | Trained proposed classifier (features → prediction) |
| `Dilated_CNN_Attention_BiLSTM.h5` | Baseline model 1 |
| `Attention_based_BiLSTM.h5` | Baseline model 2 |
| `CNN_BiLSTM.h5` | Baseline model 3 |
| `CNN_AGRU.h5` | Baseline model 4 |
| `TCN.h5` | Baseline model 5 |

### `.pkl` Files (Python Pickle)

| File | Purpose |
|------|---------|
| `train_accuracy1.pkl` | Training accuracy history (300 epochs) |
| `train_loss1.pkl` | Training loss history |
| `test_accuracy1.pkl` | Test accuracy history |
| `test_loss1.pkl` | Test loss history |

---

## Step-by-Step Pipeline Flow

### Training Flow (Main_Train.py)

```
Augumentation/ or PCOS/ (raw images)
         ↓
    Load Images & Labels
         ↓
    Gaussian Low-Pass Filter (Preprocessing)
         ↓
    CA_Res2Net Feature Extractor
         ↓
    GFSDBO Feature Selection
         ↓
    Train/Test Split (80/20)
         ↓
    Train Proposed Model (CA_CNet_EffNet)
    + Train 5 Baseline Models
         ↓
    Save .h5 Files & .npy Arrays to Features1/ or Features2/
```

### Testing Flow (Main_Test.py)

```
Features1/X_test.npy & Features1/*.h5
         ↓
    Load Pre-trained Models
         ↓
    Run Inference (All 6 Models)
         ↓
    Stack Predictions → pred.npy
         ↓
    Performance.plot()
         ↓
    Compute Metrics & Generate Charts
         ↓
    Save to Result1/
```

### GUI Flow (GUI_Test1.py / GUI_Test2.py)

```
User Selects Image (File Dialog)
         ↓
    Preprocess: Gaussian Low-Pass Filter
         ↓
    Extract Features: CA_Res2Net (Features1/CA_Res2Net.h5)
         ↓
    Select Features: Use selected_features.npy
         ↓
    Predict: CA_CNet_EffNet (Features1/CA_CNet_EffNet_proposed.h5)
         ↓
    Display Label (0 = Infected, 1 = Not Infected)
```

---

## Quick Start

### Prerequisites
- Python 3.10 (recommended; also works with 3.12 or 3.13)
- TensorFlow 2.12.0 or 2.13.0 (compatibility required for saved `.h5` files)

### Setup Environment

#### Option 1: Manual Setup (Step-by-Step)

```powershell
# Navigate to project folder
cd C:\Users\shash\Downloads\code2\code2

# Create virtual environment using Python 3.10
py -3.10 -m venv .venv

# Activate venv (PowerShell)
.\.venv\Scripts\Activate.ps1

# If blocked by execution policy, allow scripts for this session:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# Verify Python
python --version

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies one by one (recommended for debugging)
pip install tensorflow==2.12.0
pip install opencv-python==4.8.1.78
pip install numpy==1.24.3
pip install scikit-learn==1.3.2
pip install matplotlib==3.8.2
pip install pandas==2.1.3
pip install Pillow==10.1.0
pip install imgaug==0.4.0
pip install tqdm==4.66.1

# Verify installation
python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"
```

#### Option 2: Using Requirements File

Create a `requirements.txt` file in the project root with:

```
tensorflow==2.12.0
opencv-python==4.8.1.78
numpy==1.24.3
scikit-learn==1.3.2
matplotlib==3.8.2
pandas==2.1.3
Pillow==10.1.0
imgaug==0.4.0
tqdm==4.66.1
```

Then run:

```powershell
# Navigate to project folder
cd C:\Users\shash\Downloads\code2\code2

# Create and activate venv
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Allow execution (if needed)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# Upgrade pip and install all at once
python -m pip install --upgrade pip
pip install -r requirements.txt

# Verify
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} installed')"
```

#### Environment Configuration (.env)

Create a `.env` file (optional) in the project root to override default parameters:

```
# Image preprocessing
IMAGE_SIZE=256
GAUSSIAN_FILTER_CUTOFF=500

# Training parameters
TRAIN_TEST_SPLIT=0.2
BATCH_SIZE=32
EPOCHS=300
RANDOM_STATE=42

# GFSDBO feature selection
GFSDBO_NUM_AGENTS=50
GFSDBO_MAX_ITERATIONS=10

# Model and data paths (relative to project root)
FEATURES1_PATH=Features1
FEATURES2_PATH=Features2
RESULT1_PATH=Result1
RESULT2_PATH=Result2
AUGMENTATION_DATA_PATH=Augumentation
PCOS_DATA_PATH=PCOS
RAW_DATA_PATH=data
```

**Note**: The current project loads these paths directly in code, so `.env` is optional for future use.

### Dependency Details

| Package | Version | Purpose |
|---------|---------|---------|
| **tensorflow** | 2.12.0 | Deep learning framework (models, layers, training) |
| **opencv-python** | 4.8.1.78 | Image preprocessing (loading, resizing, filtering) |
| **numpy** | 1.24.3 | Numerical arrays and operations |
| **scikit-learn** | 1.3.2 | Feature selection, train/test split, metrics |
| **matplotlib** | 3.8.2 | Plotting and visualization |
| **pandas** | 2.1.3 | Data manipulation and analysis |
| **Pillow** | 10.1.0 | Image handling (PIL) for GUI display |
| **imgaug** | 0.4.0 | Image augmentation (flips, rotations) |
| **tqdm** | 4.66.1 | Progress bars for loops |

### Troubleshooting Setup

#### Issue: `py -3.10 command not found`
- **Cause**: Python 3.10 not installed or not in PATH.
- **Solution**: Download from [python.org](https://www.python.org/downloads/), ensure "Add Python to PATH" is checked during install.

#### Issue: `ModuleNotFoundError after pip install`
- **Cause**: Wrong Python interpreter or venv not activated.
- **Solution**: Verify venv is active (prompt should show `(.venv)` prefix). Run:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  which python  # or: Get-Command python
  ```

#### Issue: `pip: The term 'pip' is not recognized`
- **Cause**: venv not activated or pip not in PATH.
- **Solution**: Ensure venv is activated, then use full path:
  ```powershell
  .\.venv\Scripts\pip.exe install --upgrade pip
  ```

#### Issue: `execution of scripts is disabled on this system`
- **Cause**: PowerShell execution policy is restricted.
- **Solution**: Run this before activating venv:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
  ```
  Or permanently (for current user):
  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
  ```

#### Issue: TensorFlow installation fails or takes very long
- **Cause**: Large package size (~500 MB), slow internet, or dependency conflicts.
- **Solution**: Install with verbose output and longer timeout:
  ```powershell
  pip install --default-timeout=1000 tensorflow==2.12.0 -v
  ```
  Or install CPU-only version (smaller):
  ```powershell
  pip install tensorflow-cpu==2.12.0
  ```

### Run Scripts

#### Test & Generate Reports (Default: Features1)
```powershell
python Main_Test.py
```
**Output**: Prints metrics to console, saves charts to `Result1/`.

#### Interactive GUI (Augmented Pipeline)
```powershell
python GUI_Test1.py
```

#### Interactive GUI (PCOS Pipeline)
```powershell
python GUI_Test2.py
```

#### Single Image Demo
```powershell
python Test.py
```
**Output**: Prints prediction for hardcoded test image.

#### Full Training (Both Pipelines)
```powershell
python Main_Train.py
```
**Note**: Requires raw images in `Augumentation/` and `PCOS/` folders. Currently the script loads pre-computed `.npy` files; comment out lines 155–160 in `Main_Train.py` to fully retrain.

---

## Two Pipelines Explained

### Features1 (Augmented Dataset)
- **Source**: `Augumentation/` (class-balanced images).
- **Artifacts**: `Features1/` folder.
- **Default for**: `Main_Test.py`, `GUI_Test1.py`.
- **Results**: `Result1/`.

### Features2 (Original PCOS Dataset)
- **Source**: `PCOS/` (original data, capped at 2500 images per class).
- **Artifacts**: `Features2/` folder.
- **Test command**: `Testing('Features2','Result2')` (modify `Main_Test.py` line 45).
- **GUI**: `GUI_Test2.py`.
- **Results**: `Result2/`.

To run test for Features2, edit `Main_Test.py`:
```python
if __name__ == "__main__":
    # Testing('Features1','Result1')  # Comment out
    Testing('Features2','Result2')     # Uncomment
```

---

## Troubleshooting

### Issue: `ValueError: Unrecognized keyword arguments passed to DepthwiseConv1D: {'groups': 1}`
- **Cause**: TensorFlow/Keras version mismatch when loading `.h5` files.
- **Solution**: Install TensorFlow 2.12.0 or 2.13.0:
  ```powershell
  python -m pip uninstall -y tensorflow keras
  python -m pip install tensorflow==2.12.0
  ```

### Issue: `ModuleNotFoundError: No module named 'tensorflow'`
- **Cause**: Dependencies not installed or venv not activated.
- **Solution**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install tensorflow opencv-python numpy scikit-learn matplotlib pandas pillow imgaug tqdm
  ```

### Issue: GUI window does not appear
- **Cause**: Tkinter not available (rare on Windows, common on headless Linux).
- **Solution**: On Linux, install `python3-tk`. On Windows, Tkinter is included.

### Issue: `FileNotFoundError: [Errno 2] No such file or directory: 'Features1/X_test.npy'`
- **Cause**: Running script from wrong directory or artifacts missing.
- **Solution**: Ensure you run scripts from `C:\Users\shash\Downloads\code2\code2` where `Features1/` folder exists.

---

## Performance Metrics Produced

`Main_Test.py` and `Performance.py` compute:
- **Accuracy**: Overall correct predictions.
- **Recall**: True positive rate (sensitivity).
- **Precision**: Positive predictive value.
- **F1 Score**: Harmonic mean of precision and recall.
- **RMSE**: Root mean squared error.
- **MAE**: Mean absolute error.
- **MSE**: Mean squared error.
- **Specificity**: True negative rate.

Charts generated:
- **Confusion Matrix**: True positives/negatives vs false positives/negatives.
- **Radial Bar Charts**: Accuracy, Precision, Recall, F1, etc., compared across all 6 models.
- **Training Curves**: Loss and accuracy over 300 epochs.
- **AUC Curve**: Receiver operating characteristic curve.

---

## Key Parameters

| Parameter | Value | Location |
|-----------|-------|----------|
| Image size | 256 × 256 | `Main_Train.py`, `GUI_Test1.py`, `Test.py` |
| Gaussian filter cutoff | 500 | `Main_Train.py`, `GUI_Test1.py`, `Test.py` |
| Train/Test split | 80/20 | `Main_Train.py` |
| Epochs (training) | 300 | `CA_CNet_EffNet.py`, `Existing.py` |
| Batch size | 32 | `CA_CNet_EffNet.py`, `Existing.py` |
| Optimizer | Adam | `CA_CNet_EffNet.py`, `Existing.py` |
| Loss | Binary crossentropy | `CA_CNet_EffNet.py`, `Existing.py` |
| GFSDBO agents | 50 | `GFSDBO.py` |
| GFSDBO iterations | 10 | `GFSDBO.py` |

---

## Summary Table: File Usage

| File | Called By | Purpose |
|------|-----------|---------|
| `Main_Train.py` | User | Orchestrate training pipeline |
| `Main_Test.py` | User | Orchestrate testing & reporting |
| `GUI_Test1.py` | User | Interactive GUI (Features1) |
| `GUI_Test2.py` | User | Interactive GUI (Features2) |
| `Test.py` | User | Single-image demo |
| `Augumentation.py` | User (standalone) | Class-balance image augmentation |
| `CA_Res2Net.py` | Main_Train, GUI, Test | Feature extraction |
| `CA_CNet_EffNet.py` | Main_Train, Main_Test, GUI | Proposed classifier |
| `Existing.py` | Main_Train, Main_Test | 5 baseline models |
| `GFSDBO.py` | Main_Train | Feature selection |
| `Performance.py` | Main_Test | Metrics & visualization |

---

## Notes

1. **Pre-trained Artifacts**: The `Features1/` and `Features2/` folders already contain trained models and dataset artifacts. You can run `Main_Test.py` and the GUIs immediately without retraining.

2. **Relative Paths**: All scripts use relative paths (e.g., `Features1/`). Always run from the project root folder: `C:\Users\shash\Downloads\code2\code2`.

3. **Label Mapping**: 
   - 0 = Infected (PCOS detected)
   - 1 = Not Infected (no PCOS)

4. **Modification for Custom Data**: To use custom images:
   - Place training images in `Augumentation/infected/` and `Augumentation/notinfected/`.
   - Comment out the `.npy` loading lines in `Main_Train.py` (~155–160) to recompute features.
   - Run `Main_Train.py` to retrain.

---

## Author & References

This project implements a PCOS detection pipeline combining:
- Convolutional Attention (CA) mechanisms for feature weighting.
- Res2Net multi-scale feature extraction.
- CapsuleNet and EfficientNet-inspired architectures.
- Hybrid GFSDBO optimization for feature selection.
- Baseline deep learning models (CNN-AGRU, TCN, etc.) for comparison.

For questions or contributions, refer to the source code comments and docstrings.
