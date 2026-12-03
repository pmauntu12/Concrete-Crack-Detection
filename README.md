# Concrete Crack Detection (Hybrid DIP + ResNet18 + RBF SVM)

A CPU-friendly concrete surface crack detection pipeline designed for Windows 11 (Python 3.13.15, 16 GB RAM, CPU-only) using the **SDNET2018** dataset.

## Quick Start (Windows 11)

1. Extract this ZIP archive anywhere (for example `C:\Users\<YourName>\Concrete-Crack-Detection`).
2. Double-click **`setup_windows.bat`** (creates `venv`, installs CPU-only PyTorch + all required libraries, and verifies imports).
3. **Optional Instant Verification (No Dataset Download Needed):**
   Double-click **`run_demo.bat`** to generate synthetic cracked/uncracked concrete samples, run feature extraction, train all 3 SVM models, generate graphs/PDF reports, and open the Tkinter GUI.
4. **Full SDNET2018 Dataset Setup:**
   - Download `SDNET2018.zip` (~516 MB) from Utah State University Digital Commons.
   - Extract `D/`, `P/`, and `W/` folders into:
     ```
     dataset/raw/SDNET2018/
       ├── D/ (CD, UD)
       ├── P/ (PC, PU)
       └── W/ (WC, WU)
     ```
   - Double-click **`run_pipeline.bat`** or run commands manually inside `venv`:
     ```bat
     venv\Scripts\activate
     python scripts/prepare_dataset.py --stage final
     python scripts/split_dataset.py
     python scripts/extract_features.py
     python scripts/train_classifier.py
     python scripts/evaluate.py
     python app.py
     ```

## Three Academic Comparison Experiments
- **Model 1**: Handcrafted DIP Features only + RBF SVM
- **Model 2**: Pretrained ResNet18 Deep Embeddings (512-d) only + RBF SVM
- **Model 3**: Hybrid Fusion (DIP + ResNet18) + RBF SVM

## Optional CNN Fine-Tuning
After `split_dataset.py`, you may optionally run:
```bat
python scripts/train_cnn.py --epochs 4 --batch-size 8
```
Then re-run `extract_features.py`, `train_classifier.py`, and `evaluate.py`.
