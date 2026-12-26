# Google Colab GPU Training Guide (Extended YOLO11s / YOLO11m Runs)

Because the local workstation has an integrated Intel UHD GPU (no NVIDIA CUDA GPU), local training uses CPU (`yolo11n`, 3 epochs @ 320px) for fast reproducibility while full extended multi-architecture GPU runs are packaged in:

`ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb`

## Step-by-Step Instructions

1. **Package the audited leakage-free dataset**:
   ```powershell
   Compress-Archive -Path "TextileGuard-AI\data\prepared_fabrid_yolo\*" -DestinationPath "prepared_fabrid_yolo.zip"
   ```
2. **Upload to Google Drive**:
   Place `prepared_fabrid_yolo.zip` in `/MyDrive/TextileGuard_AI_Runs/`.
3. **Open in Google Colab**:
   - Upload `ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb` to Google Colab.
   - Select **Runtime → Change runtime type → T4 GPU (or L4/A100)**.
4. **Run All Cells**:
   - Cell 1 mounts Google Drive (`WORK_DIR = /content/drive/MyDrive/TextileGuard_AI_Runs`).
   - Cell 4 automatically checks for `weights/last.pt` and resumes seamlessly if a Colab session disconnects (`save_period=5` persists checkpoints every 5 epochs).
   - Cell 5 evaluates validation + untouched test splits and exports dynamic-shape `best.onnx`.
5. **Integrate Trained Weights Back into TextileGuard AI**:
   Copy the resulting `best.pt`, `best.onnx`, `class_names.json`, and `model_metrics.json` into `TextileGuard-AI/models/active/` and restart the FastAPI backend. The backend automatically computes the new SHA-256 checksum and registers a new `model_versions` row while preserving historical inspection provenance.
