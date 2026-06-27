# Dataset Download Instructions

This project uses the **Student Performance Factors** dataset from Kaggle.

**Dataset URL:** https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

---

## Method 1: Automatic Download (Recommended)

The project uses the `kagglehub` library to automatically download the dataset.

```bash
pip install kagglehub
```

Then run the data loader:

```python
from src.data_loader import download_dataset
download_dataset()
```

This will download and extract the dataset to `data/raw/`.

---

## Method 2: Manual Download via Kaggle API

### Step 1: Create a Kaggle Account

1. Go to https://www.kaggle.com
2. Click "Register" and create your account

### Step 2: Generate Kaggle API Token

1. Log in to Kaggle
2. Go to your account settings (click your profile picture → Settings)
3. Scroll to the "API" section
4. Click "Create New API Token"
5. A `kaggle.json` file will be downloaded

### Step 3: Configure Kaggle Credentials

#### Windows

```powershell
# Create the .kaggle directory
mkdir %USERPROFILE%\.kaggle

# Move the kaggle.json file into it
move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\

# Restrict permissions (important!)
icacls %USERPROFILE%\.kaggle\kaggle.json /inheritance:r /grant "%USERNAME%:R"
```

#### macOS / Linux

```bash
# Create the .kaggle directory
mkdir -p ~/.kaggle

# Move the kaggle.json file
mv ~/Downloads/kaggle.json ~/.kaggle/

# Restrict permissions
chmod 600 ~/.kaggle/kaggle.json
```

### Step 4: Install Kaggle CLI

```bash
pip install kaggle
```

### Step 5: Download the Dataset

```bash
kaggle datasets download -d lainguyn123/student-performance-factors
```

### Step 6: Extract the Dataset

```bash
# Windows PowerShell
Expand-Archive -Path student-performance-factors.zip -DestinationPath data/raw/

# macOS / Linux
unzip student-performance-factors.zip -d data/raw/
```

### Step 7: Verify

Check that the file exists:

```bash
# Windows
dir data\raw\StudentPerformanceFactors.csv

# macOS / Linux
ls data/raw/StudentPerformanceFactors.csv
```

| Platform | Kaggle Config Path | Command to Download |
|----------|-------------------|-------------------|
| Windows  | `%USERPROFILE%\.kaggle\kaggle.json` | `kaggle datasets download -d lainguyn123/student-performance-factors` |
| macOS    | `~/.kaggle/kaggle.json` | `kaggle datasets download -d lainguyn123/student-performance-factors` |
| Linux    | `~/.kaggle/kaggle.json` | `kaggle datasets download -d lainguyn123/student-performance-factors` |

---

## Dataset Information

| Attribute | Value |
|-----------|-------|
| **Name** | Student Performance Factors |
| **Source** | Kaggle |
| **Records** | 6,607 |
| **Features** | 20 (9 numerical, 11 categorical) |
| **Target** | `Exam_Score` |
| **License** | CC0: Public Domain |
| **Size** | ~642 KB |
