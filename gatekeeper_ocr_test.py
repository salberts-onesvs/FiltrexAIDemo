#!/usr/bin/env python3
"""
Gatekeeper + OCR Pipeline Integration Test
============================================
Chains the trained Gatekeeper model (Phase 1) with the EasyOCR preprocessing
pipeline (Phase 2) to test the full flow:

    Photo → Gatekeeper (quality check) → EasyOCR (extract serial/model) → Result

The Gatekeeper runs via TFLite for fast inference. Photos that pass quality
screening are forwarded to the EasyOCR pipeline for serial/model extraction.

Usage:
    # Single image
    python gatekeeper_ocr_test.py path/to/image.jpg

    # Batch test
    python gatekeeper_ocr_test.py --batch --dir /path/to/data_stickers --limit 50

    # Use the stricter 0.5 threshold gatekeeper
    python gatekeeper_ocr_test.py --model 0.5 --batch --limit 20

    # Save preprocessing debug images
    python gatekeeper_ocr_test.py path/to/image.jpg --debug debug_output/
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Locate the EasyOCR pipeline module (lives in ml_training_photos/)
# ---------------------------------------------------------------------------
OCR_PIPELINE_DIR = Path(r"/mnt/c/xampp/htdocs/website_rebuild/ml_training_photos")
sys.path.insert(0, str(OCR_PIPELINE_DIR))

try:
    from ocr_pipeline_easyocr import process_image, preprocess_image
except ImportError as e:
    print(f"ERROR: Could not import ocr_pipeline_easyocr: {e}")
    print(f"  Expected at: {OCR_PIPELINE_DIR / 'ocr_pipeline_easyocr.py'}")
    print(f"  Install dependency: pip install easyocr")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

# Model paths (relative to this script)
GATEKEEPER_MODELS = {
    "0.3": {
        "tflite": SCRIPT_DIR / "models" / "Gatekeeper" / "photo_quality_gatekeeper.tflite",
        "keras": SCRIPT_DIR / "models" / "Gatekeeper" / "photo_quality_gatekeeper.keras",
        "metadata": SCRIPT_DIR / "models" / "Gatekeeper" / "model_metadata.json",
    },
    "0.5": {
        "tflite": SCRIPT_DIR / "models" / "Gatekeeper_0.5" / "photo_quality_gatekeeper.tflite",
        "keras": SCRIPT_DIR / "models" / "Gatekeeper_0.5" / "photo_quality_gatekeeper.keras",
        "metadata": SCRIPT_DIR / "models" / "Gatekeeper_0.5" / "model_metadata.json",
    },
}

GATEKEEPER_INPUT_SIZE = 224

# Default data stickers directory
DEFAULT_DATA_DIR = OCR_PIPELINE_DIR / "data_stickers"


# ---------------------------------------------------------------------------
# Gatekeeper — TFLite inference
# ---------------------------------------------------------------------------

class GatekeeperModel:
    """Loads and runs the Photo Quality Gatekeeper via TFLite."""

    def __init__(self, model_variant="0.3"):
        paths = GATEKEEPER_MODELS.get(model_variant)
        if not paths:
            raise ValueError(f"Unknown model variant: {model_variant}. Use '0.3' or '0.5'")

        # Load metadata
        with open(paths["metadata"]) as f:
            self.metadata = json.load(f)

        self.threshold = self.metadata["recommended_threshold"]
        self.class_names = self.metadata["class_names"]

        # Try TFLite first, fall back to Keras
        self.interpreter = None
        self.keras_model = None

        tflite_path = paths["tflite"]
        keras_path = paths["keras"]

        if tflite_path.exists():
            self._load_tflite(tflite_path)
        elif keras_path.exists():
            self._load_keras(keras_path)
        else:
            raise FileNotFoundError(
                f"No model file found. Checked:\n"
                f"  TFLite: {tflite_path}\n"
                f"  Keras:  {keras_path}"
            )

    def _load_tflite(self, path):
        """Load model via TFLite interpreter."""
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self._input_details = self.interpreter.get_input_details()
        self._output_details = self.interpreter.get_output_details()
        print(f"  Gatekeeper loaded (TFLite): {path.name}")

    def _load_keras(self, path):
        """Fall back to full Keras model."""
        import tensorflow as tf
        self.keras_model = tf.keras.models.load_model(str(path))
        print(f"  Gatekeeper loaded (Keras): {path.name}")

    def predict(self, image_path):
        """Run gatekeeper on a single image.

        Returns:
            dict with keys: quality, score, passed, threshold
                quality: "good" or "bad"
                score: raw model output (0.0 - 1.0)
                passed: True if image passes quality check
        """
        # Load and preprocess for gatekeeper
        path_str = str(image_path)

        # Check if file exists before attempting to read
        if not os.path.isfile(path_str):
            # Hint for common WSL/Windows path mismatch
            hint = ""
            if path_str.startswith(("C:\\", "D:\\", "E:\\")):
                drive = path_str[0].lower()
                wsl_path = f"/mnt/{drive}/" + path_str[3:].replace("\\", "/")
                hint = f"\n  Hint: You appear to be using a Windows path in WSL. Try:\n    {wsl_path}"
            print(f"  ERROR: File not found: {path_str}{hint}")
            return {"quality": "bad", "score": 0.0, "passed": False,
                    "threshold": self.threshold, "error": "file_not_found"}

        img = cv2.imread(path_str)
        if img is None:
            print(f"  ERROR: File exists but could not be read (corrupt or unsupported format): {path_str}")
            return {"quality": "bad", "score": 0.0, "passed": False,
                    "threshold": self.threshold, "error": "unreadable"}

        # Resize to 224x224
        img_resized = cv2.resize(img, (GATEKEEPER_INPUT_SIZE, GATEKEEPER_INPUT_SIZE))

        # Convert BGR → RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Feed raw [0-255] pixels as float32 — the model includes
        # mobilenet_v2.preprocess_input as a built-in layer, so it
        # handles normalization internally. Do NOT pre-normalize here
        # or the model receives double-normalized input and collapses.
        input_data = np.expand_dims(img_rgb.astype(np.float32), axis=0)

        if self.interpreter:
            return self._predict_tflite(input_data)
        else:
            return self._predict_keras(input_data)

    def _predict_tflite(self, input_data):
        """Run inference via TFLite."""
        # Check expected dtype and cast if needed
        input_dtype = self._input_details[0]['dtype']
        if input_data.dtype != input_dtype:
            input_data = input_data.astype(input_dtype)

        self.interpreter.set_tensor(self._input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self._output_details[0]['index'])
        return self._interpret_score(float(output[0][0]))

    def _predict_keras(self, input_data):
        """Run inference via Keras."""
        output = self.keras_model.predict(input_data, verbose=0)
        return self._interpret_score(float(output[0][0]))

    def _interpret_score(self, score):
        """Interpret the raw sigmoid output.

        The model includes MobileNetV2 preprocess_input internally.
        Sigmoid output = P(good). High score = good quality.
        score >= threshold → good quality (accept)
        score < threshold  → bad quality (reject)
        """
        is_good = score >= self.threshold
        quality = "good" if is_good else "bad"

        return {
            "quality": quality,
            "score": round(score, 4),
            "passed": is_good,
            "threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# Combined Pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(image_path, gatekeeper, debug_dir=None):
    """Run Gatekeeper → OCR pipeline on a single image.

    Args:
        image_path: Path to image file.
        gatekeeper: GatekeeperModel instance.
        debug_dir: If set, save OCR preprocessing debug images.

    Returns:
        dict with gatekeeper result + OCR result (if passed).
    """
    # Step 1: Gatekeeper quality check
    gk_result = gatekeeper.predict(image_path)

    result = {
        "filename": Path(image_path).name,
        "gk_quality": gk_result["quality"],
        "gk_score": gk_result["score"],
        "gk_passed": gk_result["passed"],
        "gk_threshold": gk_result["threshold"],
        "gk_error": gk_result.get("error"),
        "serial": None,
        "model": None,
        "ocr_confidence": "SKIPPED",
        "ocr_mean_conf": 0,
        "ocr_action": "skipped",
        "raw_text": "",
    }

    # Step 2: If passed gatekeeper, run OCR
    if gk_result["passed"]:
        ocr_result = process_image(str(image_path), debug_dir=debug_dir)
        result["serial"] = ocr_result.get("serial")
        result["model"] = ocr_result.get("model")
        result["ocr_confidence"] = ocr_result.get("confidence", "NONE")
        result["ocr_mean_conf"] = ocr_result.get("mean_ocr_confidence", 0)
        result["ocr_action"] = ocr_result.get("action", "qr_scan")
        result["raw_text"] = ocr_result.get("raw_text", "")

    return result


# ---------------------------------------------------------------------------
# Batch Test
# ---------------------------------------------------------------------------

def batch_test(source_dir, gatekeeper, output_csv="gatekeeper_ocr_results.csv", limit=None):
    """Run full pipeline against a directory of images."""
    source = Path(source_dir)
    if not source.exists():
        print(f"ERROR: Directory not found: {source}")
        return []

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    files = sorted([
        f for f in source.iterdir()
        if f.suffix.lower() in extensions
    ])

    if limit:
        files = files[:limit]

    if not files:
        print(f"No image files found in {source}")
        return []

    print(f"\nProcessing {len(files)} images from {source}")
    print(f"Gatekeeper threshold: {gatekeeper.threshold}")
    print(f"Output: {output_csv}\n")

    results = []
    gk_counts = {"good": 0, "bad": 0}
    ocr_counts = {"HIGH": 0, "LOW": 0, "NONE": 0, "SKIPPED": 0}

    for i, filepath in enumerate(files, 1):
        result = run_full_pipeline(str(filepath), gatekeeper)
        results.append(result)
        gk_counts[result["gk_quality"]] += 1
        ocr_counts[result["ocr_confidence"]] += 1

        if i % 25 == 0 or i == len(files):
            print(
                f"  [{i}/{len(files)}]  "
                f"GK pass: {gk_counts['good']}  fail: {gk_counts['bad']}  |  "
                f"OCR HIGH: {ocr_counts['HIGH']}  LOW: {ocr_counts['LOW']}  "
                f"NONE: {ocr_counts['NONE']}  SKIP: {ocr_counts['SKIPPED']}"
            )

    # Write CSV
    fieldnames = [
        "filename", "gk_quality", "gk_score", "gk_passed", "gk_threshold",
        "serial", "model", "ocr_confidence", "ocr_mean_conf", "ocr_action", "raw_text",
    ]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Summary
    total = len(results)
    gk_pass = gk_counts["good"]
    print(f"\n{'='*60}")
    print(f"  GATEKEEPER + OCR PIPELINE — BATCH RESULTS")
    print(f"{'='*60}")
    print(f"  Total images:       {total:>5}")
    print(f"")
    print(f"  GATEKEEPER:")
    print(f"    Passed (good):    {gk_pass:>5}  ({_pct(gk_pass, total)})")
    print(f"    Failed (bad):     {gk_counts['bad']:>5}  ({_pct(gk_counts['bad'], total)})")
    print(f"")
    print(f"  OCR (of {gk_pass} passed):")
    print(f"    HIGH confidence:  {ocr_counts['HIGH']:>5}  ({_pct(ocr_counts['HIGH'], gk_pass)})")
    print(f"    LOW confidence:   {ocr_counts['LOW']:>5}  ({_pct(ocr_counts['LOW'], gk_pass)})")
    print(f"    NONE (no match):  {ocr_counts['NONE']:>5}  ({_pct(ocr_counts['NONE'], gk_pass)})")
    print(f"{'='*60}")
    print(f"  Results saved to: {output_csv}")
    print()
    print("Next steps:")
    print("  1. Open CSV — check gk_quality column for false rejects")
    print("  2. For gk_passed=True rows, check serial/model extraction accuracy")
    print("  3. Tune gatekeeper threshold or OCR preprocessing as needed")

    return results


def _pct(count, total):
    if total == 0:
        return "0.0%"
    return f"{count / total * 100:.1f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Gatekeeper + OCR Pipeline — end-to-end test"
    )
    parser.add_argument(
        "image", nargs="?",
        help="Path to a single image to process",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Run batch test against a directory of images",
    )
    parser.add_argument(
        "--dir", default=str(DEFAULT_DATA_DIR),
        help=f"Source directory for batch mode (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output", default="gatekeeper_ocr_results.csv",
        help="Output CSV path (default: gatekeeper_ocr_results.csv)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max images to process in batch mode",
    )
    parser.add_argument(
        "--model", choices=["0.3", "0.5"], default="0.5",
        help="Gatekeeper model variant: 0.3 (lenient) or 0.5 (strict, default) threshold",
    )
    parser.add_argument(
        "--debug", default=None,
        help="Directory to save OCR preprocessing debug images (single image mode)",
    )

    args = parser.parse_args()

    # Load gatekeeper
    print(f"Loading Gatekeeper (threshold={args.model})...")
    try:
        gatekeeper = GatekeeperModel(model_variant=args.model)
    except Exception as e:
        print(f"ERROR loading gatekeeper: {e}")
        sys.exit(1)

    if args.batch:
        batch_test(args.dir, gatekeeper, output_csv=args.output, limit=args.limit)

    elif args.image:
        result = run_full_pipeline(args.image, gatekeeper, debug_dir=args.debug)

        print(f"\n{'='*50}")
        print(f"  File:         {result['filename']}")
        print(f"{'='*50}")

        if result["gk_error"]:
            error = result["gk_error"]
            if error == "file_not_found":
                print(f"  ERROR: Image file not found!")
                print(f"  Path: {args.image}")
            elif error == "unreadable":
                print(f"  ERROR: Image file exists but could not be read")
                print(f"  (corrupt or unsupported format)")
            else:
                print(f"  ERROR: {error}")
            print(f"{'='*50}")
        else:
            print(f"  GATEKEEPER:")
            print(f"    Quality:    {result['gk_quality'].upper()}")
            print(f"    Score:      {result['gk_score']}  (threshold: {result['gk_threshold']})")
            print(f"    Passed:     {'YES' if result['gk_passed'] else 'NO'}")

            if result["gk_passed"]:
                print(f"")
                print(f"  OCR EXTRACTION:")
                print(f"    Serial #:   {result['serial'] or '(not found)'}")
                print(f"    Model #:    {result['model'] or '(not found)'}")
                print(f"    Confidence: {result['ocr_confidence']}  (OCR avg: {result['ocr_mean_conf']})")
                print(f"    Action:     {result['ocr_action']}")
                print(f"    Raw text:   {result['raw_text'][:150]}")
            else:
                print(f"")
                print(f"  OCR: SKIPPED (photo failed quality check)")
                print(f"  Action: manual_entry or retake photo")
            print(f"{'='*50}")

    else:
        parser.print_help()
        print("\nExamples:")
        print(f"  python gatekeeper_ocr_test.py {DEFAULT_DATA_DIR}/unit_153795.jpg")
        print(f"  python gatekeeper_ocr_test.py --batch --limit 25")
        print(f"  python gatekeeper_ocr_test.py --model 0.5 --batch --dir {DEFAULT_DATA_DIR}")


if __name__ == "__main__":
    main()
