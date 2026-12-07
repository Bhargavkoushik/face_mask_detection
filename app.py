"""Local Gradio web application for MaskGuard AI."""

import argparse
import os
import warnings

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import joblib
import numpy as np
import torch
from PIL import Image
from scipy.spatial.distance import cdist

from maskguard_core import (
    CBIR_INDEX_PATH,
    CNN_INFERENCE_TRANSFORM,
    LABEL_COLORS,
    LABEL_NAMES,
    MOBILENET_WEIGHTS_PATH,
    OUTPUTS_DIR,
    SVM_PIPELINE_PATH,
    apply_gamma_correction,
    apply_morphological_ops,
    build_mobilenet_v2,
    detect_faces,
    extract_cbir_descriptor,
    extract_fused_feature_single,
)

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CHOICES = ["MobileNetV2 (CNN)", "HOG+Gabor+PCA+SVM (Enhanced)"]

mobilenet = None
mobilenet_trained = False
svm_pipeline = None
cbir_descriptors = None
cbir_patches = None
cbir_labels = None


def load_artifacts() -> list[str]:
    """Load trained MobileNetV2, SVM pipeline, and CBIR index if available."""
    global mobilenet, mobilenet_trained, svm_pipeline, cbir_descriptors, cbir_patches, cbir_labels
    warnings_list = []

    if MOBILENET_WEIGHTS_PATH.exists():
        mobilenet = build_mobilenet_v2(DEVICE, pretrained=False)
        mobilenet.load_state_dict(torch.load(MOBILENET_WEIGHTS_PATH, map_location=DEVICE))
        mobilenet.eval()
        mobilenet_trained = True
    else:
        mobilenet = build_mobilenet_v2(DEVICE, pretrained=False)
        mobilenet.eval()
        warnings_list.append(
            "MobileNetV2 checkpoint not found (`models/mask_mobilenet_best.pth`). Run `python train.py` for trained predictions."
        )

    if SVM_PIPELINE_PATH.exists():
        svm_pipeline = joblib.load(SVM_PIPELINE_PATH)
    else:
        warnings_list.append(
            "SVM pipeline not found (`models/svm_pipeline.joblib`). Run `python train.py` to enable Fused SVM classification."
        )

    if CBIR_INDEX_PATH.exists():
        data = np.load(CBIR_INDEX_PATH)
        cbir_descriptors = data["descriptors"]
        cbir_patches = data["patches"]
        cbir_labels = data["labels"]
    else:
        warnings_list.append(
            "CBIR index not found (`models/cbir_index.npz`). Run `python train.py` to enable Visual Retrieval (CBIR)."
        )

    return warnings_list


def _to_bgr(input_image: np.ndarray | None) -> np.ndarray | None:
    if input_image is None:
        return None
    if input_image.shape[-1] == 4:
        return cv2.cvtColor(input_image, cv2.COLOR_RGBA2BGR)
    if input_image.shape[-1] == 3:
        return cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    return None


def detect_and_classify(frame_bgr: np.ndarray, use_svm_baseline: bool = False, sensitivity: float = 1.0):
    """Detect faces and classify mask status using MobileNetV2 or Fused SVM."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_boxes = detect_faces(gray, sensitivity=sensitivity)
    results = []

    for x1, y1, x2, y2 in face_boxes:
        w, h = x2 - x1, y2 - y1
        margin_x, margin_y = int(0.1 * w), int(0.1 * h)
        fx1 = max(0, x1 - margin_x)
        fy1 = max(0, y1 - margin_y)
        fx2 = min(frame_bgr.shape[1], x2 + margin_x)
        fy2 = min(frame_bgr.shape[0], y2 + margin_y)
        face_patch = frame_bgr[fy1:fy2, fx1:fx2]
        if face_patch.size == 0:
            continue

        face_resized = cv2.resize(face_patch, (128, 128))
        if use_svm_baseline:
            if svm_pipeline is None:
                raise RuntimeError("Fused SVM model is not trained yet. Run `python train.py` first.")
            face_svm = cv2.resize(face_patch, (64, 64))
            fused_feat = extract_fused_feature_single(face_svm).reshape(1, -1)
            proba = svm_pipeline.predict_proba(fused_feat)[0]
            pred_idx = int(np.argmax(proba))
            conf = float(proba[pred_idx])
        else:
            img_pil = Image.fromarray(cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB))
            tensor = CNN_INFERENCE_TRANSFORM(img_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(mobilenet(tensor), dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])

        morph_mask, _, morph_vis = apply_morphological_ops(face_resized)
        mask_coverage = float(np.sum(morph_mask > 0) / morph_mask.size * 100)

        results.append({
            "bbox": (fx1, fy1, fx2, fy2),
            "label_idx": pred_idx,
            "label": LABEL_NAMES[pred_idx],
            "conf": conf,
            "morph_vis": morph_vis,
            "mask_coverage": mask_coverage,
        })

    return results, len(face_boxes)


def draw_detections(frame_bgr: np.ndarray, results: list[dict]) -> np.ndarray:
    """Draw bounding boxes, predictions, coverage, and header summary onto a BGR frame."""
    output = frame_bgr.copy()
    _, w = output.shape[:2]

    for res in results:
        x1, y1, x2, y2 = res["bbox"]
        color = LABEL_COLORS[res["label_idx"]]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label_txt = f"{res['label']} {res['conf'] * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(output, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(output, label_txt, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(output, f"Cov: {res['mask_coverage']:.1f}%", (x1 + 4, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.rectangle(output, (0, 0), (w, 70), (8, 8, 12), -1)
    cv2.putText(output, "MASKGUARD AI", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 180), 2)
    with_count = sum(1 for r in results if r["label_idx"] == 0)
    without_count = sum(1 for r in results if r["label_idx"] == 1)
    wrong_count = sum(1 for r in results if r["label_idx"] == 2)
    cv2.putText(
        output,
        f"Faces: {len(results)}  Masked: {with_count}  Unmasked: {without_count}  Wrong: {wrong_count}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
    )
    return output


def gradio_detect_image(input_image, model_choice, show_morph, sensitivity):
    frame = _to_bgr(input_image)
    if frame is None:
        return None, None, "No valid image provided."
    frame = cv2.resize(frame, (640, 480))
    use_svm = model_choice == "HOG+Gabor+PCA+SVM (Enhanced)"

    try:
        results, face_count = detect_and_classify(frame, use_svm_baseline=use_svm, sensitivity=sensitivity)
    except RuntimeError as exc:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), None, str(exc)

    output_frame = draw_detections(frame, results)
    morph_grid = None
    if show_morph and results:
        morph_panels = [r["morph_vis"] for r in results[:4]]
        while len(morph_panels) < 4:
            morph_panels.append(np.zeros((128, 128, 3), dtype=np.uint8))
        morph_grid = cv2.cvtColor(
            np.vstack([np.hstack(morph_panels[:2]), np.hstack(morph_panels[2:4])]),
            cv2.COLOR_BGR2RGB,
        )

    stats_lines = [f"Total Faces Detected: {face_count}", f"Detection Sensitivity: {sensitivity:.1f}"]
    if not use_svm and not mobilenet_trained:
        stats_lines.append("WARNING: MobileNetV2 weights not loaded; run `python train.py` for trained accuracy.")
    if results:
        for i, res in enumerate(results):
            stats_lines.append(
                f"Face {i + 1}: {res['label']} - {res['conf'] * 100:.1f}% | Coverage: {res['mask_coverage']:.1f}%"
            )
        compliance = sum(1 for r in results if r["label_idx"] == 0) / len(results) * 100
        stats_lines.extend([f"\nMask Compliance Rate: {compliance:.1f}%", f"Model: {model_choice}"])
    else:
        stats_lines.extend(["\nNo faces detected.", "Try increasing the Detection Sensitivity slider!"])

    return cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB), morph_grid, "\n".join(stats_lines)


def webcam_stream_with_stats(webcam_frame, model_choice, sensitivity, night_mode):
    frame = _to_bgr(webcam_frame)
    if frame is None:
        return None, "Waiting for webcam..."

    frame = cv2.resize(frame, (640, 480))
    night_applied, brightness_val, gamma_val = False, 0.0, 1.0
    if night_mode:
        frame, night_applied, brightness_val, gamma_val = apply_gamma_correction(frame, auto=True)

    use_svm = model_choice == "HOG+Gabor+PCA+SVM (Enhanced)"
    try:
        results, face_count = detect_and_classify(frame, use_svm_baseline=use_svm, sensitivity=sensitivity)
    except RuntimeError as exc:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), str(exc)

    if results:
        annotated = draw_detections(frame, results)
        lines = [f"Faces: {face_count}"]
        for i, r in enumerate(results):
            lines.append(f"  #{i + 1}: {r['label']} ({r['conf'] * 100:.0f}%)")
        compliance = sum(1 for r in results if r["label_idx"] == 0) / len(results) * 100
        lines.append(f"Compliance: {compliance:.0f}%")
        if night_mode:
            status = f"gamma={gamma_val:.2f}" if night_applied else "bright enough, no correction"
            lines.append(f"Night Mode: ON ({status})")
            lines.append(f"Brightness: {brightness_val:.0f}/255")
        stats = "\n".join(lines)
    else:
        _, w = frame.shape[:2]
        annotated = frame.copy()
        cv2.rectangle(annotated, (0, 0), (w, 70), (8, 8, 12), -1)
        cv2.putText(annotated, "MASKGUARD AI - SCANNING...", (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        cv2.putText(annotated, "No face detected", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        stats = "No face detected\nIncrease sensitivity slider!"

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), stats


def gradio_detect_video(input_video_path, model_choice, frame_skip):
    if input_video_path is None:
        return None, "No video uploaded."
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        return None, "Could not open video file."

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = str(OUTPUTS_DIR / "maskguard_output.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    frame_idx = processed = total_faces = total_masked = 0
    skip = max(1, int(frame_skip))
    use_svm = model_choice == "HOG+Gabor+PCA+SVM (Enhanced)"

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % skip != 0:
                frame_idx += 1
                continue
            frame_bgr = cv2.resize(frame_bgr, (640, 480))
            results, face_count = detect_and_classify(frame_bgr, use_svm_baseline=use_svm, sensitivity=1.0)
            annotated = draw_detections(frame_bgr, results)
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / skip, (w, h))
            writer.write(annotated)
            total_faces += face_count
            total_masked += sum(1 for r in results if r["label_idx"] == 0)
            processed += 1
            frame_idx += 1
    except RuntimeError as exc:
        return None, str(exc)
    finally:
        cap.release()
        if writer:
            writer.release()

    avg_faces = total_faces / processed if processed > 0 else 0
    overall_compliance = total_masked / total_faces * 100 if total_faces > 0 else 0
    summary = (
        f"Total Input Frames: {total_frames}\n"
        f"Frames Processed: {processed} (every {skip} frame(s))\n"
        f"Total Faces Detected: {total_faces}\n"
        f"Avg Faces Per Frame: {avg_faces:.1f}\n"
        f"Overall Mask Compliance: {overall_compliance:.1f}%\n"
        f"Model Used: {model_choice}\n"
        f"Output saved to: {out_path}"
    )
    return out_path, summary


def cbir_visual_explanation(input_image):
    frame = _to_bgr(input_image)
    if frame is None:
        return None, "No valid image provided."
    if svm_pipeline is None or cbir_descriptors is None:
        return None, "SVM pipeline and CBIR index are not built yet. Run `python train.py` first."

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_boxes = detect_faces(gray, sensitivity=1.0)
    if not face_boxes:
        face_patch = cv2.resize(frame, (64, 64))
    else:
        x1, y1, x2, y2 = face_boxes[0]
        crop = frame[y1:y2, x1:x2]
        face_patch = cv2.resize(crop if crop.size > 0 else frame, (64, 64))

    fused_feat = extract_fused_feature_single(face_patch).reshape(1, -1)
    prediction = int(svm_pipeline.predict(fused_feat)[0])
    proba = svm_pipeline.predict_proba(fused_feat)[0]

    query_desc = extract_cbir_descriptor(face_patch).reshape(1, -1)
    distances = cdist(query_desc, cbir_descriptors, metric="cosine")[0]
    top3_idx = np.argsort(distances)[:3]

    cell_size, padding = 150, 10
    canvas_w = (cell_size + padding) * 4 + padding
    canvas_h = cell_size * 2 + padding * 3 + 60
    canvas = np.full((canvas_h, canvas_w, 3), (12, 18, 7), dtype=np.uint8)

    y_off, x_off = padding + 30, padding
    canvas[y_off : y_off + cell_size, x_off : x_off + cell_size] = cv2.resize(face_patch, (cell_size, cell_size))
    cv2.putText(canvas, "YOUR QUERY", (x_off, y_off - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 204), 1)
    pred_label = LABEL_NAMES[prediction]
    pred_conf = proba[prediction] * 100
    cv2.putText(canvas, pred_label, (x_off, y_off + cell_size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, LABEL_COLORS[prediction], 1)
    cv2.putText(canvas, f"{pred_conf:.1f}% conf", (x_off, y_off + cell_size + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    explanation_lines = [
        f"Prediction: {pred_label} ({pred_conf:.1f}% confidence)",
        "",
        "--- Top-3 Most Similar Training Examples ---",
    ]
    matching = 0
    for i, idx in enumerate(top3_idx):
        lbl_idx = int(cbir_labels[idx])
        dist = float(distances[idx])
        sim_pct = max(0.0, 1.0 - dist) * 100
        if lbl_idx == prediction:
            matching += 1

        x_pos = padding + (i + 1) * (cell_size + padding)
        border_color = LABEL_COLORS[lbl_idx]
        cv2.rectangle(canvas, (x_pos - 2, y_off - 2), (x_pos + cell_size + 2, y_off + cell_size + 2), border_color, 2)
        canvas[y_off : y_off + cell_size, x_pos : x_pos + cell_size] = cv2.resize(cbir_patches[idx], (cell_size, cell_size))
        cv2.putText(canvas, f"#{i + 1} Match", (x_pos, y_off - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 229, 204), 1)
        cv2.putText(canvas, LABEL_NAMES[lbl_idx], (x_pos, y_off + cell_size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, border_color, 1)
        cv2.putText(canvas, f"Sim: {sim_pct:.0f}%", (x_pos, y_off + cell_size + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)
        explanation_lines.append(f"  #{i + 1}: {LABEL_NAMES[lbl_idx]} (similarity: {sim_pct:.1f}%)")

    explanation_lines.extend([
        "",
        "Classifier: HOG+Gabor+HSV -> StandardScaler -> PCA -> SVM",
        f"{matching}/3 similar examples match the prediction.",
    ])
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), "\n".join(explanation_lines)


def build_ui(startup_warnings: list[str]) -> tuple[gr.Blocks, gr.themes.ThemeClass, str]:
    teal_theme = gr.themes.Base(
        primary_hue="teal",
        secondary_hue="cyan",
        neutral_hue="slate",
        font=["DM Mono", "monospace"],
    ).set(
        body_background_fill="#040d0f",
        block_background_fill="#071214",
        block_border_color="#0d3338",
        input_background_fill="#0a1a1d",
        button_primary_background_fill="#007a7a",
        button_primary_background_fill_hover="#009999",
    )

    custom_css = """
    #title-block { background: linear-gradient(135deg, #040d0f 0%, #071a1d 50%, #040d0f 100%); border: 1px solid #009999; border-radius: 12px; padding: 24px; margin-bottom: 16px; text-align: center; }
    #title-block h1 { font-family: 'DM Mono', monospace; font-size: 2.2rem; color: #00e5cc; letter-spacing: 4px; text-transform: uppercase; text-shadow: 0 0 20px rgba(0, 229, 204, 0.45); }
    #title-block p { color: #4a9a9a; font-family: 'DM Mono', monospace; font-size: 0.85rem; letter-spacing: 2px; }
    .stats-box { background: #071214; border: 1px solid #0d3338; border-radius: 8px; font-family: 'DM Mono', monospace; color: #00e5cc; }
    .gradio-container { max-width: 1400px !important; }
    """

    with gr.Blocks(title="MaskGuard AI") as demo:
        with gr.Column(elem_id="title-block"):
            gr.HTML(
                "<h1>MASKGUARD AI</h1>"
                "<p>Real-Time Face Mask Detection &mdash; HOG+Gabor Fusion &middot; PCA Pipeline &middot; CBIR Explainability &middot; Night Mode &middot; MobileNetV2</p>"
            )
        if startup_warnings:
            gr.Markdown("**Setup Notice:**\n" + "\n".join(f"- {w}" for w in startup_warnings))

        with gr.Tabs():
            with gr.Tab("Webcam (Real-Time)"):
                with gr.Row():
                    with gr.Column(scale=2):
                        webcam_stream = gr.Image(label="Live Webcam Feed", sources=["webcam"], streaming=True, type="numpy", height=480)
                        webcam_output = gr.Image(label="Detection Output (Real-Time)", height=480)
                    with gr.Column(scale=1):
                        gr.Markdown("### Controls")
                        cam_model = gr.Radio(choices=MODEL_CHOICES, value="MobileNetV2 (CNN)", label="Classifier Model")
                        cam_sensitivity = gr.Slider(minimum=0.0, maximum=2.0, step=0.1, value=1.0, label="Detection Sensitivity")
                        cam_night_mode = gr.Checkbox(label="Auto-Night Mode (Gamma Correction)", value=False)
                        gr.Markdown("### Live Stats")
                        cam_stats = gr.Textbox(label="", lines=10, interactive=False, elem_classes="stats-box", value="Waiting for webcam...")
                webcam_stream.stream(
                    fn=webcam_stream_with_stats,
                    inputs=[webcam_stream, cam_model, cam_sensitivity, cam_night_mode],
                    outputs=[webcam_output, cam_stats],
                    stream_every=0.1,
                )

            with gr.Tab("Image Detection"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_img = gr.Image(label="Upload Image", type="numpy", height=280)
                        img_model = gr.Radio(choices=MODEL_CHOICES, value="MobileNetV2 (CNN)", label="Classifier")
                        img_sensitivity = gr.Slider(minimum=0.0, maximum=2.0, step=0.1, value=1.0, label="Detection Sensitivity")
                        img_show_morph = gr.Checkbox(label="Show Morphological Analysis", value=True)
                        img_run_btn = gr.Button("DETECT MASKS", variant="primary")
                        img_stats = gr.Textbox(label="Report", lines=8, interactive=False, elem_classes="stats-box")
                    with gr.Column(scale=2):
                        img_detection_out = gr.Image(label="Detection Result", height=400)
                        img_morph_out = gr.Image(label="Morphology", height=260)
                img_run_btn.click(
                    fn=gradio_detect_image,
                    inputs=[input_img, img_model, img_show_morph, img_sensitivity],
                    outputs=[img_detection_out, img_morph_out, img_stats],
                )

            with gr.Tab("Video Detection"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_video = gr.Video(label="Upload Video")
                        vid_model = gr.Radio(choices=MODEL_CHOICES, value="MobileNetV2 (CNN)", label="Classifier")
                        frame_skip = gr.Slider(minimum=1, maximum=5, step=1, value=2, label="Frame Skip")
                        vid_run_btn = gr.Button("PROCESS VIDEO", variant="primary")
                        vid_stats = gr.Textbox(label="Summary", lines=8, interactive=False, elem_classes="stats-box")
                    with gr.Column(scale=2):
                        vid_output = gr.Video(label="Annotated Video")
                vid_run_btn.click(
                    fn=gradio_detect_video,
                    inputs=[input_video, vid_model, frame_skip],
                    outputs=[vid_output, vid_stats],
                )

            with gr.Tab("Visual Retrieval (CBIR)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        cbir_input = gr.Image(label="Upload a Face Image", type="numpy", height=300)
                        cbir_run_btn = gr.Button("FIND SIMILAR AND EXPLAIN", variant="primary")
                        cbir_explanation = gr.Textbox(label="Explanation", lines=12, interactive=False, elem_classes="stats-box")
                    with gr.Column(scale=2):
                        cbir_result = gr.Image(label="Query + Top-3 Similar Training Examples", height=420)
                cbir_run_btn.click(
                    fn=cbir_visual_explanation,
                    inputs=[cbir_input],
                    outputs=[cbir_result, cbir_explanation],
                )
    return demo, teal_theme, custom_css


def main():
    parser = argparse.ArgumentParser(description="Launch MaskGuard AI Gradio app.")
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    startup_warnings = load_artifacts()
    for w in startup_warnings:
        print(f"[WARNING] {w}")

    demo, teal_theme, custom_css = build_ui(startup_warnings)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=teal_theme,
        css=custom_css,
    )


if __name__ == "__main__":
    main()
