# Getting Started

## 🚀 Setting Up Your Environment

This guide walks you through installing Python, NumPy, and all required dependencies for the **Mastering NumPy** course. Choose the path that works best for your operating system and workflow.

```{admonition} Quick Start (30 seconds)
:class: tip
If you already have Python 3.10+ installed, run:
```bash
pip install numpy scipy matplotlib pandas jupyter numba
```
Then verify with the test script at the bottom of this page.
```

---

## 📋 Prerequisites

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **Python** | 3.10 | 3.12+ |
| **RAM** | 4 GB | 8 GB+ |
| **Disk space** | 2 GB | 5 GB (with datasets) |
| **OS** | Windows 10+, macOS 12+, Linux | Same |

---

## 🔵 Option 1: Anaconda Distribution

Best for beginners who want everything pre-bundled.

```{admonition} What is Anaconda?
:class: info
Anaconda is a Python distribution that includes Python, NumPy, SciPy, pandas, Matplotlib, Jupyter, and 250+ other scientific packages — all pre-installed and managed by the `conda` package manager. It's the most popular choice for data science.
```

### Step 1: Download and Install

1. Visit [anaconda.com/download](https://www.anaconda.com/download)
2. Download the **Python 3.12+** installer for your OS
3. Run the installer:
   - **Windows:** Double-click `.exe`, check "Add Anaconda to PATH" (recommended)
   - **macOS:** Double-click `.pkg` and follow the wizard
   - **Linux:** Run `bash Anaconda3-202x.xx-Linux-x86_64.sh`

```{admonition} Installer Size
:class: warning
The Anaconda installer is ~700 MB. It installs ~3 GB of packages. If you want a lighter alternative, choose Miniforge below.
```

### Step 2: Verify Installation

```bash
conda --version
# Expected: conda 24.x.x

python --version
# Expected: Python 3.12.x
```

### Step 3: Create Course Environment

```bash
# Create a dedicated environment for this course
conda create -n mastering-numpy python=3.12 -y

# Activate it
conda activate mastering-numpy

# Install core packages
conda install numpy scipy matplotlib pandas jupyter jupyterlab -y

# Install additional packages
conda install numba xarray dask -y
pip install rasterio gdal seaborn plotly scikit-learn
```

---

## 🟢 Option 2: Miniforge (Lightweight)

Best for users who want `conda` without bloat, or prefer open-source-only defaults.

```{admonition} Miniforge vs. Anaconda
:class: tip
**Miniforge** is a minimal conda installer that uses the community-maintained `conda-forge` channel by default. It installs only what you need — typically **under 200 MB** for the base installation.
```

### Step 1: Download and Install

1. Visit [github.com/conda-forge/miniforge](https://github.com/conda-forge/miniforge)
2. Download the **Miniforge3** installer for your OS
3. Run the installer:
   - **Windows:** Double-click `.exe`
   - **macOS/Linux:** `bash Miniforge3-*.sh`

### Step 2: Create Course Environment

```bash
# Create environment
conda create -n mastering-numpy python=3.12 numpy scipy matplotlib pandas jupyter jupyterlab numba xarray -y

# Activate it
conda activate mastering-numpy

# Additional packages via pip
pip install rasterio gdal seaborn plotly scikit-learn dask
```

```{admonition} conda-forge Channel
:class: info
Miniforge uses `conda-forge` as the default channel. If you need packages not found there, use `pip` or add channels with `conda config --append channels defaults`.
```

---

## 🟣 Option 3: pip + venv (Vanilla Python)

Best for users who already manage Python with `pyenv` or the system Python and prefer pip.

```bash
# Create a virtual environment
python -m venv mastering-numpy-env

# Activate it
# Windows:
mastering-numpy-env\Scripts\activate
# macOS/Linux:
source mastering-numpy-env/bin/activate

# Upgrade pip
python -m pip install --upgrade pip

# Install NumPy and friends
pip install numpy scipy matplotlib pandas jupyter jupyterlab numba

# Additional packages
pip install xarray dask rasterio gdal seaborn plotly scikit-learn
```

---

## 🛠️ Setting Up VS Code

VS Code is the recommended editor for this course due to its excellent Python and Jupyter support.

### Step 1: Install VS Code

Download from [code.visualstudio.com](https://code.visualstudio.com/)

### Step 2: Install Extensions

Open the Extensions view (`Ctrl+Shift+X` or `Cmd+Shift+X`) and install:

| Extension | ID | Purpose |
|-----------|----|---------|
| 🐍 **Python** | `ms-python.python` | Python language support |
| 📓 **Jupyter** | `ms-toolsai.jupyter` | Native Jupyter notebook editor |
| 🔬 **Jupyter Keymap** | `ms-toolsai.jupyter-keymap` | Jupyter keyboard shortcuts |
| 📊 **Rainbow CSV** | `mechatroner.rainbow-csv` | Colorized CSV viewing |
| ⚡ **GitLens** | `eamodio.gitlens` | Git integration |

### Step 3: Select the Interpreter

1. Open any `.py` file in your course folder
2. Press `Ctrl+Shift+P` → "Python: Select Interpreter"
3. Choose the one inside your `mastering-numpy` environment:
   - Conda: Look for `~\anaconda3\envs\mastering-numpy\python.exe`
   - venv: Look for `mastering-numpy-env\Scripts\python.exe`

---

## 📓 Jupyter Notebook & JupyterLab

### Launching

```bash
# From your activated environment:

# Jupyter Notebook (classic interface)
jupyter notebook

# JupyterLab (modern interface — recommended)
jupyter lab
```

A browser window will open at `http://localhost:8888`.

```{admonition} Keep the Terminal Open
:class: warning
Do not close the terminal window while Jupyter is running — closing it will shut down the server. Use `Ctrl+C` to stop Jupyter gracefully when you're done.
```

### Using Jupyter with Your Environment

If the `mastering-numpy` kernel doesn't appear automatically:

```bash
# Install ipykernel in your environment
conda activate mastering-numpy
pip install ipykernel

# Register the kernel
python -m ipykernel install --user --name mastering-numpy --display-name "Python (mastering-numpy)"
```

After running this, refresh JupyterLab and select **Python (mastering-numpy)** from the kernel picker.

---

## ☁️ Google Colab (No Installation)

For users who prefer a zero-install, cloud-based environment:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Select **File → New Notebook**
3. Run the setup cell:

```python
# Install NumPy and friends (Colab has them pre-installed, but this ensures versions)
!pip install numpy scipy matplotlib pandas seaborn numba
```

```{admonition} Colab Limitations
:class: warning
Google Colab is great for quick prototyping and learning, but has limitations:
- **Session timeout** after ~90 minutes of inactivity
- **Limited RAM/disk** (varies by account tier)
- **No persistent storage** — download your notebooks regularly
- **No GPU for NumPy** (GPU is only for TensorFlow/PyTorch)
- **Latex/MyST rendering** may differ from local Jupyter
```

### Mounting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')

# Now you can save/load arrays to Drive
import numpy as np
arr = np.array([1, 2, 3])
np.save('/content/drive/MyDrive/my_array.npy', arr)
```

---

## ✅ Verifying Your Installation

Run this script to confirm everything is installed correctly:

```python
"""
verify_installation.py — Check that all course dependencies are installed.
Run with: python verify_installation.py
"""

import sys
import importlib
import platform


def check_package(name, min_version=None):
    """Check if a package is installed and meets version requirements."""
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        ok = True
        if min_version and version != "unknown":
            from packaging import version as v
            ok = v.parse(version) >= v.parse(min_version)
        return ok, version
    except ImportError:
        return False, None


print(f"{'='*60}")
print(f"  Mastering NumPy — Installation Verification")
print(f"{'='*60}")
print()
print(f"  Python:      {platform.python_version()}")
print(f"  Platform:    {platform.system()} {platform.release()}")
print(f"  Architecture: {platform.machine()}")
print()

REQUIRED = [
    ("numpy", "1.26.0"),
    ("scipy", "1.11.0"),
    ("matplotlib", "3.7.0"),
    ("pandas", "2.0.0"),
]

OPTIONAL = [
    ("jupyter", None),
    ("numba", "0.58.0"),
    ("xarray", None),
    ("dask", None),
    ("sklearn", None),
    ("rasterio", None),
    ("osgeo.gdal", None),
    ("seaborn", None),
    ("plotly", None),
]

print("  --- Required Packages ---")
all_ok = True
for pkg, min_ver in REQUIRED:
    ok, ver = check_package(pkg, min_ver)
    status = "✅" if ok else "❌"
    version_str = f"v{ver}" if ver else "NOT FOUND"
    print(f"  {status} {pkg:20s} {version_str}")
    if not ok:
        all_ok = False

print()
print("  --- Optional Packages ---")
for pkg, min_ver in OPTIONAL:
    ok, ver = check_package(pkg, min_ver)
    status = "✅" if ok else "⬜"
    version_str = f"v{ver}" if ver else "not installed"
    print(f"  {status} {pkg:20s} {version_str}")

print()
if all_ok:
    print("  ✅ All required packages installed successfully!")
    print("  You're ready to start the course.")
else:
    print("  ❌ Some required packages are missing.")
    print("  Run: pip install numpy scipy matplotlib pandas")

print(f"{'='*60}")
```

### Quick NumPy Sanity Check

```python
import numpy as np

# Test basic creation
a = np.array([1, 2, 3])
b = np.ones((3, 3))
c = np.random.randn(1000)

# Test operations
assert a.shape == (3,), "Shape mismatch"
assert b.shape == (3, 3), "Shape mismatch"
assert np.isclose(c.mean(), 0, atol=0.1), "Mean should be ~0"
assert np.isclose(c.std(), 1, atol=0.1), "Std should be ~1"
assert np.array_equal(a * 2, np.array([2, 4, 6]))

# Test linear algebra
A = np.array([[1, 2], [3, 4]])
inv_A = np.linalg.inv(A)
assert np.allclose(A @ inv_A, np.eye(2)), "Inverse failed"

# Show versions
print(f"✅ NumPy version: {np.__version__}")
print(f"✅ Installation verified — all tests passed!")

# Show NumPy build info
print(f"   BLAS: {np.__config__.__dict__.get('blas', {}).get('libraries', 'unknown')}")
print(f"   LAPACK: {np.__config__.__dict__.get('lapack', {}).get('libraries', 'unknown')}")
```

```{admonition} Expected Output
:class: tip
```
✅ NumPy version: 1.26.x
✅ Installation verified — all tests passed!
   BLAS: ['mkl_rt']  (or 'openblas' or 'libblas')
   LAPACK: ['mkl_rt'] (or 'openblas' or 'liblapack')
```
```

---

## 🔧 Troubleshooting

### Common Issues

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| `pip: command not found` | Python not in PATH | Reinstall Python with "Add to PATH" checked, or use full path |
| `numpy` import fails | Not installed | `pip install numpy` in your activated environment |
| `No module named 'numpy'` in Jupyter | Wrong kernel selected | Register your kernel with `ipykernel` (see above) |
| Slow NumPy operations | No BLAS/LAPACK | Install `numpy` via conda (includes MKL): `conda install numpy` |
| `ImportError: DLL load failed` (Windows) | Missing VC++ runtime | Install [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| Jupyter kernel dies on large arrays | Out of memory | Reduce array size, close other programs, or add RAM |
| `conda` very slow | Network issues or channel | Use `conda config --set channel_priority flexible` |

### Getting Help

- 🔍 **NumPy Documentation:** [numpy.org/doc/stable](https://numpy.org/doc/stable)
- ❓ **Stack Overflow:** Tag your question with `[numpy]`
- 💬 **NumPy Discord:** [numpy.org/community](https://numpy.org/community)
- 🐛 **Course Issues:** Open an issue on the course GitHub repo

```{admonition} Environment Management Cheat Sheet
:class: info
| Command | What It Does |
|---------|-------------|
| `conda activate mastering-numpy` | Activate the course environment |
| `conda deactivate` | Exit the environment |
| `conda env list` | List all environments |
| `conda env remove -n mastering-numpy` | Delete the environment (start fresh) |
| `pip list --format=freeze > requirements.txt` | Export environment to file |
| `pip install -r requirements.txt` | Restore environment from file |
```

---

## 📦 Complete Package List

Everything you'll need for the entire course:

### Core (Required)

```bash
pip install numpy scipy matplotlib pandas
```

### Development Tools

```bash
pip install jupyter jupyterlab ipykernel
```

### Performance & Advanced

```bash
pip install numba dask numexpr line_profiler memory_profiler
```

### Visualization

```bash
pip install seaborn plotly
```

### Geospatial (Projects 1–9)

```bash
pip install rasterio gdal xarray rioxarray
```

### Machine Learning (Module 12, Project 10)

```bash
pip install scikit-learn
```

### One-Line Everything

```bash
pip install numpy scipy matplotlib pandas jupyter jupyterlab numba dask numexpr line_profiler memory_profiler seaborn plotly rasterio gdal xarray rioxarray scikit-learn
```

```{admonition} Windows Users: GDAL Note
:class: warning
On Windows, `pip install gdal` may fail because GDAL requires compiled C++ binaries. If you encounter errors, install GDAL via conda instead:
```bash
conda install -c conda-forge gdal
```
Or download a pre-compiled wheel from [Christopher Gohlke's site](https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal).
```
```

---

## 🎯 Next Steps

Once your environment is verified:

- [ ] Read the **[Syllabus](syllabus.md)** to plan your learning path
- [ ] Open **Module 1** to begin: `notebooks/module01-introduction.ipynb`
- [ ] Join the course community (link in GitHub repo)
- [ ] Download the datasets: `git clone https://github.com/birhekobo/mastering-numpy`

```{admonition} You're All Set!
:class: tip
✅ Python installed
✅ Environment created
✅ NumPy verified
✅ VS Code configured
✅ Jupyter ready
📚 **Time to learn NumPy!** Head to [Module 1](../modules/module01-introduction.md) to begin.
```
