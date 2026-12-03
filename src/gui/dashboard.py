from pathlib import Path
from typing import Dict, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from config import (
    PREDICTIONS_DIR,
    SVM_CNN_PATH,
    SVM_DIP_PATH,
    SVM_FUSION_PATH,
    ensure_directories,
)
from src.classification.svm_classifier import CrackSVMClassifier
from src.feature_extraction.cnn_features import ResNet18FeatureExtractor
from src.feature_extraction.dip_features import extract_dip_features
from src.preprocessing.image_preprocessing import load_image_rgb, run_dip_pipeline


class CrackDetectionApp:
    """Tkinter desktop interface for single-image DIP inspection & crack classification."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Concrete Crack Detection — Hybrid DIP + ResNet18 + SVM")
        self.root.geometry("1120x740")
        self.root.configure(bg="#F8FAFC")

        ensure_directories()

        self.current_image_path: Optional[Path] = None
        self.current_stages: Optional[Dict[str, object]] = None
        self.current_prediction_text: str = ""
        self.photo_refs: Dict[str, ImageTk.PhotoImage] = {}

        self.cnn_extractor: Optional[ResNet18FeatureExtractor] = None
        self.models: Dict[str, CrackSVMClassifier] = {}
        self._load_available_models()
        self._build_ui()

    def _load_available_models(self) -> None:
        model_map = {
            "Model 3: DIP + ResNet18 (Fusion)": SVM_FUSION_PATH,
            "Model 2: ResNet18 Only": SVM_CNN_PATH,
            "Model 1: DIP Features Only": SVM_DIP_PATH,
        }
        for label, path in model_map.items():
            if path.exists():
                try:
                    self.models[label] = CrackSVMClassifier.load(path)
                except Exception as exc:
                    print(f"[GUI] Could not load {path}: {exc}")

    def _get_cnn_extractor(self) -> ResNet18FeatureExtractor:
        if self.cnn_extractor is None:
            self.cnn_extractor = ResNet18FeatureExtractor()
        return self.cnn_extractor

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#0F172A", height=64)
        header.pack(fill=tk.X)

        tk.Label(
            header,
            text="Concrete Crack Detection Studio",
            font=("Segoe UI", 16, "bold"),
            fg="#FFFFFF",
            bg="#0F172A",
        ).pack(side=tk.LEFT, padx=20, pady=14)

        controls = tk.Frame(self.root, bg="#FFFFFF", pady=12, padx=20, highlightthickness=1, highlightbackground="#E2E8F0")
        controls.pack(fill=tk.X, padx=16, pady=(14, 10))

        tk.Button(
            controls,
            text="Upload Concrete Image",
            command=self.on_upload_image,
            font=("Segoe UI", 10, "bold"),
            bg="#2563EB",
            fg="#FFFFFF",
            padx=14,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(controls, text="Active Classifier:", bg="#FFFFFF", fg="#334155", font=("Segoe UI", 10)).pack(side=tk.LEFT)

        available_names = list(self.models.keys()) if self.models else ["No trained SVM found (DIP preview only)"]
        self.model_var = tk.StringVar(value=available_names[0])
        self.model_combo = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=available_names,
            state="readonly",
            width=34,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(6, 12))

        tk.Button(
            controls,
            text="Analyze Image",
            command=self.on_analyze_image,
            font=("Segoe UI", 10, "bold"),
            bg="#0F172A",
            fg="#FFFFFF",
            padx=14,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            controls,
            text="Save Annotated Output",
            command=self.on_save_prediction,
            font=("Segoe UI", 10),
            bg="#E2E8F0",
            fg="#0F172A",
            padx=12,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        ).pack(side=tk.LEFT)

        # Result banner
        self.result_frame = tk.Frame(self.root, bg="#FFFFFF", padx=20, pady=12, highlightthickness=1, highlightbackground="#E2E8F0")
        self.result_frame.pack(fill=tk.X, padx=16, pady=(0, 10))

        self.result_label = tk.Label(
            self.result_frame,
            text="Load a 256x256 or standard concrete surface image to begin inspection.",
            font=("Segoe UI", 13, "bold"),
            fg="#1E293B",
            bg="#FFFFFF",
        )
        self.result_label.pack(side=tk.LEFT)

        self.stats_label = tk.Label(
            self.result_frame,
            text="",
            font=("Consolas", 10),
            fg="#475569",
            bg="#FFFFFF",
        )
        self.stats_label.pack(side=tk.RIGHT)

        # 2x3 image stage grid
        grid_frame = tk.Frame(self.root, bg="#F8FAFC")
        grid_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))

        self.stage_titles = [
            ("rgb", "1. Original RGB"),
            ("clahe", "2. Grayscale + CLAHE"),
            ("sobel", "3. Sobel Gradient"),
            ("canny", "4. Canny Edges"),
            ("otsu_binary", "5. Otsu Threshold"),
            ("morph_closed", "6. Morphological Mask"),
        ]
        self.stage_labels: Dict[str, tk.Label] = {}

        for idx, (key, title) in enumerate(self.stage_titles):
            r, c = divmod(idx, 3)
            card = tk.Frame(grid_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E2E8F0", padx=8, pady=8)
            card.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)
            grid_frame.grid_rowconfigure(r, weight=1)
            grid_frame.grid_columnconfigure(c, weight=1)

            tk.Label(card, text=title, font=("Segoe UI", 10, "bold"), bg="#FFFFFF", fg="#334155").pack(anchor="w", pady=(0, 6))
            img_holder = tk.Label(card, bg="#F1F5F9", text="No image", fg="#94A3B8")
            img_holder.pack(fill=tk.BOTH, expand=True)
            self.stage_labels[key] = img_holder

    def on_upload_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Concrete Surface Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")],
        )
        if not file_path:
            return
        self.current_image_path = Path(file_path)
        self.on_analyze_image()

    def _render_stage_image(self, key: str, array: np.ndarray) -> None:
        if array.ndim == 2:
            pil_img = Image.fromarray(array).convert("RGB")
        else:
            pil_img = Image.fromarray(array)
        pil_img = pil_img.resize((220, 220), Image.Resampling.BILINEAR)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.photo_refs[key] = tk_img
        self.stage_labels[key].configure(image=tk_img, text="")

    def on_analyze_image(self) -> None:
        if self.current_image_path is None:
            messagebox.showinfo("No Image", "Please click 'Upload Concrete Image' first.")
            return

        rgb_img = load_image_rgb(self.current_image_path)
        stages = run_dip_pipeline(rgb_img)
        self.current_stages = stages

        for key, _ in self.stage_titles:
            self._render_stage_image(key, stages[key])  # type: ignore[arg-type]

        canny = stages["canny"]
        edge_density = float(np.mean(canny > 0)) * 100.0  # type: ignore[operator]
        otsu_thresh = float(stages["otsu_thresh"])  # type: ignore[arg-type]

        selected = self.model_var.get()
        if selected in self.models:
            clf = self.models[selected]
            dip_vec = extract_dip_features(rgb_img).reshape(1, -1)

            if "Model 1" in selected:
                X = dip_vec
            elif "Model 2" in selected:
                cnn_vec = self._get_cnn_extractor().extract_single_rgb(rgb_img).reshape(1, -1)
                X = cnn_vec
            else:
                cnn_vec = self._get_cnn_extractor().extract_single_rgb(rgb_img).reshape(1, -1)
                X = np.hstack([dip_vec, cnn_vec])

            pred = int(clf.predict(X)[0])
            probs = clf.predict_proba(X)[0]
            crack_prob = float(probs[1]) * 100.0

            if pred == 1:
                self.current_prediction_text = f"CRACK DETECTED ({crack_prob:.1f}% confidence)"
                self.result_label.configure(text=self.current_prediction_text, fg="#DC2626")
            else:
                self.current_prediction_text = f"NO CRACK ({100.0 - crack_prob:.1f}% confidence)"
                self.result_label.configure(text=self.current_prediction_text, fg="#16A34A")
        else:
            self.current_prediction_text = "DIP PREVIEW ONLY (Run train_classifier.py to enable SVM)"
            self.result_label.configure(text=self.current_prediction_text, fg="#D97706")

        self.stats_label.configure(
            text=f"Edge Density: {edge_density:.2f}%  |  Otsu Threshold: {otsu_thresh:.0f}"
        )

    def on_save_prediction(self) -> None:
        if self.current_stages is None or self.current_image_path is None:
            messagebox.showinfo("Nothing to Save", "Analyze an image before saving.")
            return

        rgb = self.current_stages["rgb"].copy()  # type: ignore[union-attr]
        canny = self.current_stages["canny"]  # type: ignore[assignment]
        overlay = rgb.copy()
        overlay[canny > 0] = [220, 38, 38]  # Highlight crack edges in red

        blended = cv2.addWeighted(rgb, 0.72, overlay, 0.28, 0)
        bgr_out = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        cv2.putText(
            bgr_out,
            self.current_prediction_text[:45],
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        out_file = PREDICTIONS_DIR / f"pred_{self.current_image_path.stem}.png"
        cv2.imwrite(str(out_file), bgr_out)
        messagebox.showinfo("Saved", f"Saved annotated image to:\n{out_file}")


def launch_dashboard() -> None:
    root = tk.Tk()
    CrackDetectionApp(root)
    root.mainloop()
