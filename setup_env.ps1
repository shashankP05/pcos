# PCOS Detection System - Automated Environment Setup
# Run this script in PowerShell from the project root folder
# Usage: .\setup_env.ps1

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "PCOS Detection System - Environment Setup" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Allow script execution policy
Write-Host "[1/5] Setting PowerShell execution policy for this session..." -ForegroundColor Yellow
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
Write-Host "✓ Execution policy set." -ForegroundColor Green
Write-Host ""

# Step 2: Create virtual environment
Write-Host "[2/5] Creating Python 3.10 virtual environment (.venv)..." -ForegroundColor Yellow
if (Test-Path ".\.venv") {
    Write-Host "⚠ Virtual environment already exists. Skipping..." -ForegroundColor Yellow
} else {
    py -3.10 -m venv .venv
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Virtual environment created." -ForegroundColor Green
    } else {
        Write-Host "✗ Error creating virtual environment. Ensure Python 3.10 is installed." -ForegroundColor Red
        exit 1
    }
}
Write-Host ""

# Step 3: Activate virtual environment
Write-Host "[3/5] Activating virtual environment..." -ForegroundColor Yellow
& ".\.venv\Scripts\Activate.ps1"
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Virtual environment activated." -ForegroundColor Green
} else {
    Write-Host "✗ Error activating virtual environment." -ForegroundColor Red
    exit 1
}
Write-Host ""

# Step 4: Upgrade pip and install dependencies
Write-Host "[4/5] Upgrading pip and installing dependencies..." -ForegroundColor Yellow
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠ Warning: pip upgrade had an issue, continuing anyway..." -ForegroundColor Yellow
}

Write-Host "Installing packages from requirements.txt..." -ForegroundColor Yellow
pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ All dependencies installed successfully." -ForegroundColor Green
} else {
    Write-Host "✗ Error installing dependencies." -ForegroundColor Red
    exit 1
}
Write-Host ""

# Step 5: Verify installation
Write-Host "[5/5] Verifying installation..." -ForegroundColor Yellow
$tensorflow_version = python -c "import tensorflow as tf; print(tf.__version__)"
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ TensorFlow version: $tensorflow_version" -ForegroundColor Green
} else {
    Write-Host "✗ Error verifying TensorFlow." -ForegroundColor Red
    exit 1
}
Write-Host ""

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "✓ Environment setup completed successfully!" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Run the test: python Main_Test.py" -ForegroundColor White
Write-Host "2. Open GUI: python GUI_Test1.py (or GUI_Test2.py)" -ForegroundColor White
Write-Host "3. Demo image: python Test.py" -ForegroundColor White
Write-Host "4. Full training: python Main_Train.py (requires raw image data)" -ForegroundColor White
Write-Host ""
Write-Host "For more details, see README.md" -ForegroundColor Cyan
Write-Host ""
