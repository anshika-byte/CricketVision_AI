# ============================================================
# CRICKET SHOT CLASSIFICATION - NOTEBOOK-CONSISTENT STREAMLIT APP
#
# Known dataset videos:
#   Uses the exact precomputed 16x708 sequence created by
#   notebook Cell 15. This guarantees the same input features
#   as notebook validation/testing for those video IDs.
#
# New/unseen videos:
#   Recreates the notebook preprocessing from the uploaded video:
#   1) 16 uniformly sampled frames, 224x224, JPEG quality 90
#   2) YOLO person box from 4 representative frames
#   3) Median box + 20% padding, JPEG quality 95
#   4) MediaPipe pose from original sampled frames
#   5) MobileNetV3-Small official transforms, 576 features
#   6) RGB(576) + Pose(132), then checkpoint normalization
#
# IMPORTANT:
#   Exact notebook prediction matching is guaranteed only when
#   the uploaded filename stem exists in the notebook's saved
#   RGB_POSE_SEQUENCES/{train,val,test}_X.npy files.
#   For unseen videos, inference is a fresh extraction and may
#   differ slightly due to decoder/library/model-version differences.
# ============================================================

import gc
import os
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)
from ultralytics import YOLO


# ============================================================
# 1. PATHS AND CONSTANTS
# ============================================================




# ============================================================
# 1. PATHS AND CONSTANTS - LOCAL + STREAMLIT CLOUD
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Model checkpoint
PROJECT_ROOT = BASE_DIR

CHECKPOINT_PATH = (
    BASE_DIR / "Saved_Models" / "rgb_pose_final_best.pth"
)

# Notebook feature sequences
SEQUENCE_DIR = BASE_DIR / "RGB_POSE_SEQUENCES"

# YOLO model
YOLO_MODEL_PATH = BASE_DIR / "yolo11n.pt"

# Output folders
CORRECT_OUTPUT_DIR = BASE_DIR / "Correct_Predicted_Videos"
DEBUG_DIR = BASE_DIR / "Debug_App_Sequences"

CLASS_NAMES = [
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep",
]

SEQ_LEN = 16
FRAME_WIDTH = 224
FRAME_HEIGHT = 224
RGB_DIM = 576
POSE_DIM = 132
INPUT_DIM = RGB_DIM + POSE_DIM

JPEG_FRAME_QUALITY = 90
JPEG_CROP_QUALITY = 95

YOLO_CONFIDENCE = 0.25
YOLO_IOU = 0.45
PERSON_CLASS_ID = 0
REPRESENTATIVE_FRAMES = 4
PADDING_RATIO = 0.20

DEVICE = torch.device("cpu")



# ============================================================
# 2. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Cricket Shot Classification",
    page_icon="🏏",
    layout="wide",
)

st.title("🏏 Cricket Shot Classification by AMAN")
st.caption(
    "MobileNetV3-Small RGB + MediaPipe Pose + BiGRU with temporal attention"
)

st.info(
    "Known notebook videos use their saved notebook sequences for "
    "consistent predictions. New videos are processed from raw frames."
)


# ============================================================
# 3. EXACT MODEL ARCHITECTURE FROM NOTEBOOK CELL 17
# ============================================================

class ImprovedRGBPoseModel(nn.Module):
    def __init__(
        self,
        rgb_dim=576,
        pose_dim=132,
        rgb_projection=128,
        pose_projection=64,
        gru_hidden=96,
        num_classes=10,
    ):
        super().__init__()

        self.rgb_branch = nn.Sequential(
            nn.Linear(rgb_dim, rgb_projection),
            nn.LayerNorm(rgb_projection),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        self.pose_branch = nn.Sequential(
            nn.Linear(pose_dim, pose_projection),
            nn.LayerNorm(pose_projection),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        fused_dim = rgb_projection + pose_projection
        gru_output_dim = gru_hidden * 2

        self.gru = nn.GRU(
            input_size=fused_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.attention = nn.Sequential(
            nn.Linear(gru_output_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        rgb = x[:, :, :RGB_DIM]
        pose = x[:, :, RGB_DIM:]

        rgb_features = self.rgb_branch(rgb)
        pose_features = self.pose_branch(pose)

        fused = torch.cat(
            [rgb_features, pose_features],
            dim=-1,
        )

        gru_output, _ = self.gru(fused)

        attention_scores = self.attention(gru_output)
        attention_weights = torch.softmax(attention_scores, dim=1)

        context = torch.sum(
            gru_output * attention_weights,
            dim=1,
        )

        return self.classifier(context)


# ============================================================
# 4. LOAD MODEL + FEATURE EXTRACTORS
# ============================================================

@st.cache_resource(show_spinner="Loading checkpoint and feature extractors...")
def load_models():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    class_names = checkpoint.get("class_names", CLASS_NAMES)

    model = ImprovedRGBPoseModel(
        rgb_dim=int(checkpoint["rgb_dim"]),
        pose_dim=int(checkpoint["pose_dim"]),
        rgb_projection=int(checkpoint["rgb_projection"]),
        pose_projection=int(checkpoint["pose_projection"]),
        gru_hidden=int(checkpoint["gru_hidden"]),
        num_classes=int(checkpoint["num_classes"]),
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    weights = MobileNet_V3_Small_Weights.DEFAULT
    mobilenet = mobilenet_v3_small(weights=weights)
    mobilenet.classifier = nn.Identity()

    for parameter in mobilenet.parameters():
        parameter.requires_grad = False

    mobilenet = mobilenet.to(DEVICE)
    mobilenet.eval()

    preprocess = weights.transforms()
    yolo_model = YOLO(str(YOLO_MODEL_PATH))

    return checkpoint, model, mobilenet, preprocess, yolo_model, class_names


# ============================================================
# 5. NOTEBOOK SEQUENCE INDEX
#    Cell 15 saved these exact arrays.
# ============================================================

@st.cache_resource(show_spinner="Indexing saved notebook sequences...")
def load_notebook_sequence_index():
    index = {}
    available_splits = []

    for split in ("train", "val", "test"):
        x_path = SEQUENCE_DIR / f"{split}_X.npy"
        ids_path = SEQUENCE_DIR / f"{split}_video_ids.npy"

        if not x_path.exists() or not ids_path.exists():
            continue

        video_ids = np.load(ids_path, allow_pickle=False)

        for row_index, video_id in enumerate(video_ids):
            key = Path(str(video_id)).stem.lower()
            if key in index:
                raise ValueError(
                    f"Duplicate video ID across saved splits: {key}"
                )
            index[key] = (split, row_index)

        available_splits.append(split)

    return index, available_splits


def get_notebook_sequence(video_stem, sequence_index):
    key = Path(video_stem).stem.lower()
    if key not in sequence_index:
        return None, None

    split, row_index = sequence_index[key]
    x_path = SEQUENCE_DIR / f"{split}_X.npy"

    sequences = np.load(x_path, mmap_mode="r")
    sequence = np.asarray(sequences[row_index], dtype=np.float32)

    if sequence.shape != (SEQ_LEN, INPUT_DIM):
        raise ValueError(
            f"Saved notebook sequence for {key} has shape "
            f"{sequence.shape}; expected {(SEQ_LEN, INPUT_DIM)}."
        )

    return sequence, {
        "source": f"Saved notebook sequence ({split})",
        "sampled_frames": SEQ_LEN,
        "feature_shape": str(sequence.shape),
    }


# ============================================================
# 6. JPEG ROUND-TRIP
#    Mirrors notebook cv2.imwrite + cv2.imread.
# ============================================================

def jpeg_roundtrip(image, quality):
    ok, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok:
        raise RuntimeError("Could not encode JPEG image.")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Could not decode JPEG image.")

    return decoded


# ============================================================
# 7. NOTEBOOK CELL 6 - FRAME EXTRACTION
# ============================================================

def extract_notebook_frames(video_bytes, filename):
    suffix = Path(filename).suffix.lower() or ".mp4"
    temp_path = None
    frames = []

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as tmp:
            tmp.write(video_bytes)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            raise RuntimeError(
                "OpenCV could not open this video. Try MP4 or AVI."
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if total_frames <= 0:
            total_frames = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                total_frames += 1

            cap.release()
            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():
                raise RuntimeError("Could not reopen video.")

        if total_frames <= 0:
            raise RuntimeError("No frames found in video.")

        if total_frames <= SEQ_LEN:
            selected_indices = np.arange(total_frames, dtype=np.int64)
        else:
            selected_indices = np.linspace(
                0,
                total_frames - 1,
                SEQ_LEN,
                dtype=np.int64,
            )

        selected_set = set(selected_indices.tolist())
        current_frame = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if current_frame in selected_set:
                resized = cv2.resize(
                    frame,
                    (FRAME_WIDTH, FRAME_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                frames.append(
                    jpeg_roundtrip(resized, JPEG_FRAME_QUALITY)
                )

            current_frame += 1

        cap.release()

        if not frames:
            raise RuntimeError("No sampled frames could be extracted.")

        return frames, total_frames, fps

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ============================================================
# 8. NOTEBOOK CELL 9 - YOLO PERSON BOX
# ============================================================

def detect_notebook_player_box(frames, yolo_model):
    n = len(frames)

    if n <= REPRESENTATIVE_FRAMES:
        representative_indices = list(range(n))
    else:
        representative_indices = np.linspace(
            0,
            n - 1,
            REPRESENTATIVE_FRAMES,
            dtype=int,
        ).tolist()

    detected_boxes = []

    for frame_index in representative_indices:
        results = yolo_model.predict(
            source=frames[frame_index],
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU,
            classes=[PERSON_CLASS_ID],
            device="cpu",
            verbose=False,
        )

        if (
            not results
            or results[0].boxes is None
            or len(results[0].boxes) == 0
        ):
            continue

        boxes = results[0].boxes
        confidences = boxes.conf.detach().cpu().numpy()
        xyxy = boxes.xyxy.detach().cpu().numpy()

        best_index = int(np.argmax(confidences))
        detected_boxes.append(xyxy[best_index])

    if not detected_boxes:
        return None, len(representative_indices), 0

    median_box = np.median(
        np.asarray(detected_boxes, dtype=np.float32),
        axis=0,
    )

    return median_box, len(representative_indices), len(detected_boxes)


# ============================================================
# 9. NOTEBOOK CELL 9 - PLAYER CROP
# ============================================================

def crop_player_like_notebook(image, box):
    if box is None:
        return image.copy()

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = box_width * PADDING_RATIO
    pad_y = box_height * PADDING_RATIO

    x1 = int(max(0, x1 - pad_x))
    y1 = int(max(0, y1 - pad_y))
    x2 = int(min(width, x2 + pad_x))
    y2 = int(min(height, y2 + pad_y))

    if x2 <= x1 or y2 <= y1:
        return image.copy()

    cropped = image[y1:y2, x1:x2]

    if cropped is None or cropped.size == 0:
        return image.copy()

    return jpeg_roundtrip(cropped, JPEG_CROP_QUALITY)


# ============================================================
# 10. NOTEBOOK CELL 10 - MEDIAPIPE POSE
# ============================================================

def extract_pose_features(image, pose_detector):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(rgb_image)

    if results.pose_landmarks is None:
        return np.zeros(POSE_DIM, dtype=np.float32), 0

    features = []
    for landmark in results.pose_landmarks.landmark:
        features.extend([
            float(landmark.x),
            float(landmark.y),
            float(landmark.z),
            float(landmark.visibility),
        ])

    features = np.asarray(features, dtype=np.float32)

    if features.shape != (POSE_DIM,):
        return np.zeros(POSE_DIM, dtype=np.float32), 0

    return features, 1


# ============================================================
# 11. RAW VIDEO FEATURE EXTRACTION (UNSEEN VIDEOS)
# ============================================================

def extract_raw_video_sequence(
    video_bytes,
    filename,
    mobilenet,
    preprocess,
    yolo_model,
):
    frames, total_frames, fps = extract_notebook_frames(
        video_bytes,
        filename,
    )

    player_box, representative_count, successful_detections = (
        detect_notebook_player_box(frames, yolo_model)
    )

    rgb_features = []
    pose_features = []
    valid_pose_count = 0

    with mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.20,
        min_tracking_confidence=0.20,
    ) as pose_detector:

        for original_frame in frames:
            player_crop = crop_player_like_notebook(
                original_frame,
                player_box,
            )

            crop_rgb = cv2.cvtColor(
                player_crop,
                cv2.COLOR_BGR2RGB,
            )

            pil_image = Image.fromarray(crop_rgb)
            image_tensor = preprocess(pil_image).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                feature = mobilenet(image_tensor)

            rgb_vector = (
                feature.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
                .reshape(-1)
            )

            if rgb_vector.shape != (RGB_DIM,):
                raise RuntimeError(
                    f"MobileNet returned {rgb_vector.shape}; "
                    f"expected ({RGB_DIM},)."
                )

            rgb_features.append(rgb_vector)

            pose_vector, pose_valid = extract_pose_features(
                original_frame,
                pose_detector,
            )
            pose_features.append(pose_vector)
            valid_pose_count += pose_valid

            pil_image.close()
            del image_tensor, feature

    rgb_features = np.asarray(rgb_features, dtype=np.float32)
    pose_features = np.asarray(pose_features, dtype=np.float32)

    fused = np.concatenate(
        [rgb_features, pose_features],
        axis=1,
    ).astype(np.float32)

    if len(fused) < SEQ_LEN:
        fused = np.pad(
            fused,
            ((0, SEQ_LEN - len(fused)), (0, 0)),
            mode="edge",
        )
    elif len(fused) > SEQ_LEN:
        indices = np.linspace(
            0,
            len(fused) - 1,
            SEQ_LEN,
        ).round().astype(int)
        fused = fused[indices]

    if fused.shape != (SEQ_LEN, INPUT_DIM):
        raise RuntimeError(
            f"Extracted sequence has shape {fused.shape}; "
            f"expected {(SEQ_LEN, INPUT_DIM)}."
        )

    diagnostics = {
        "source": "Fresh raw-video feature extraction",
        "source_frames": total_frames,
        "sampled_frames": len(frames),
        "fps": fps,
        "representative_frames": representative_count,
        "successful_person_detections": successful_detections,
        "player_box_found": player_box is not None,
        "valid_pose_frames": valid_pose_count,
        "feature_shape": str(fused.shape),
    }

    return fused, diagnostics


# ============================================================
# 12. CHECKPOINT NORMALIZATION + PREDICTION
# ============================================================

def normalize_sequence_like_notebook(sequence, checkpoint):
    sequence = np.nan_to_num(
        sequence,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    rgb = sequence[:, :RGB_DIM]
    pose = sequence[:, RGB_DIM:]

    rgb_mean = np.asarray(checkpoint["rgb_mean"], dtype=np.float32).reshape(-1)
    rgb_std = np.asarray(checkpoint["rgb_std"], dtype=np.float32).reshape(-1)
    pose_mean = np.asarray(checkpoint["pose_mean"], dtype=np.float32).reshape(-1)
    pose_std = np.asarray(checkpoint["pose_std"], dtype=np.float32).reshape(-1)

    # Same safeguards used during checkpoint training.
    rgb_std = np.where(rgb_std < 1e-6, 1.0, rgb_std)
    pose_std = np.where(pose_std < 1e-6, 1.0, pose_std)

    rgb = (rgb - rgb_mean) / rgb_std
    pose = (pose - pose_mean) / pose_std

    return np.concatenate([rgb, pose], axis=1).astype(np.float32)


def predict_sequence(sequence, checkpoint, model, class_names):
    normalized = normalize_sequence_like_notebook(
        sequence,
        checkpoint,
    )

    tensor = torch.tensor(
        normalized,
        dtype=torch.float32,
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities,
    }


# ============================================================
# 13. LOAD COMPONENTS
# ============================================================

try:
    (
        checkpoint,
        model,
        mobilenet,
        preprocess,
        yolo_model,
        loaded_class_names,
    ) = load_models()

    st.success("Trained checkpoint and feature extractors loaded.")

    sequence_index, available_splits = load_notebook_sequence_index()

    st.caption(
        f"Notebook sequence cache: {len(sequence_index)} videos "
        f"({', '.join(available_splits) if available_splits else 'none found'})"
    )

except Exception as error:
    st.error(f"Could not load model or notebook sequences: {error}")
    st.stop()


# ============================================================
# 14. UPLOAD AND PREDICT
# ============================================================

uploaded_files = st.file_uploader(
    "Upload one or more cricket videos",
    type=["mp4", "avi", "mov", "mkv"],
    accept_multiple_files=True,
)

if st.button(
    "Predict uploaded videos",
    type="primary",
    disabled=not uploaded_files,
):
    new_results = []
    progress = st.progress(0)
    status = st.empty()

    for index, uploaded_file in enumerate(uploaded_files):
        status.write(
            f"Processing {index + 1}/{len(uploaded_files)}: "
            f"{uploaded_file.name}"
        )

        try:
            video_bytes = uploaded_file.getvalue()
            video_stem = Path(uploaded_file.name).stem

            # ------------------------------------------------
            # FIRST: use exact notebook sequence if this is a
            # video already present in train/val/test sequences.
            # ------------------------------------------------
            sequence, diagnostics = get_notebook_sequence(
                video_stem,
                sequence_index,
            )

            if sequence is None:
                # ------------------------------------------------
                # SECOND: unseen video - extract from raw video.
                # ------------------------------------------------
                sequence, diagnostics = extract_raw_video_sequence(
                    video_bytes=video_bytes,
                    filename=uploaded_file.name,
                    mobilenet=mobilenet,
                    preprocess=preprocess,
                    yolo_model=yolo_model,
                )

            # Save features for optional debugging.
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            debug_file = DEBUG_DIR / f"{video_stem}_app_sequence.npy"
            np.save(debug_file, sequence)

            prediction = predict_sequence(
                sequence=sequence,
                checkpoint=checkpoint,
                model=model,
                class_names=loaded_class_names,
            )

            new_results.append({
                "filename": uploaded_file.name,
                "video_bytes": video_bytes,
                "predicted_class": prediction["predicted_class"],
                "confidence": prediction["confidence"],
                "probabilities": prediction["probabilities"].tolist(),
                "diagnostics": diagnostics,
                "error": None,
            })

        except Exception as error:
            new_results.append({
                "filename": uploaded_file.name,
                "video_bytes": uploaded_file.getvalue(),
                "predicted_class": None,
                "confidence": 0.0,
                "probabilities": [],
                "diagnostics": {},
                "error": str(error),
            })

        progress.progress((index + 1) / len(uploaded_files))
        gc.collect()

    st.session_state["cricket_video_results"] = new_results
    status.success("Video processing completed.")


# ============================================================
# 15. DISPLAY RESULTS + ACTUAL CLASS SELECTION
# ============================================================

results = st.session_state.get("cricket_video_results", [])

if results:
    st.divider()
    st.subheader("Prediction results")

    for index, result in enumerate(results):
        with st.container(border=True):
            st.markdown(f"**{result['filename']}**")

            if result["error"]:
                st.error(result["error"])
                continue

            left, right = st.columns(2)

            with left:
                st.metric(
                    "Predicted shot",
                    result["predicted_class"].replace("_", " ").title(),
                )
                st.metric(
                    "Model confidence",
                    f"{result['confidence'] * 100:.2f}%",
                )

            with right:
                probabilities = np.asarray(
                    result["probabilities"],
                    dtype=np.float32,
                )
                top_indices = np.argsort(probabilities)[::-1][:3]

                st.write("Top 3 predictions")
                for rank, class_index in enumerate(top_indices, start=1):
                    class_name = loaded_class_names[int(class_index)]
                    probability = float(probabilities[class_index])
                    st.write(
                        f"{rank}. **{class_name.replace('_', ' ').title()}** "
                        f"— {probability * 100:.2f}%"
                    )

            with st.expander("Preprocessing diagnostics"):
                st.write(result["diagnostics"])

            actual_class = st.selectbox(
                "Select the actual shot for this video",
                options=loaded_class_names,
                key=f"actual_class_{index}_{result['filename']}",
                format_func=lambda value: value.replace("_", " ").title(),
            )

            if actual_class == result["predicted_class"]:
                st.success(
                    "Actual class matches the prediction. "
                    "This video can be saved as correctly classified."
                )
            else:
                st.warning(
                    "Actual class does not match the prediction. "
                    "This video will not be saved in the correct folder."
                )

    st.divider()

    if st.button(
        "Save all correctly predicted videos",
        type="primary",
    ):
        saved_count = 0
        skipped_count = 0

        for index, result in enumerate(results):
            if result["error"] or result["predicted_class"] is None:
                skipped_count += 1
                continue

            actual_key = f"actual_class_{index}_{result['filename']}"
            actual_class = st.session_state.get(actual_key)

            if actual_class != result["predicted_class"]:
                skipped_count += 1
                continue

            class_dir = CORRECT_OUTPUT_DIR / result["predicted_class"]
            class_dir.mkdir(parents=True, exist_ok=True)

            destination = class_dir / Path(result["filename"]).name

            if destination.exists():
                stem = destination.stem
                suffix = destination.suffix
                counter = 1
                while destination.exists():
                    destination = class_dir / f"{stem}_{counter}{suffix}"
                    counter += 1

            with open(destination, "wb") as output_file:
                output_file.write(result["video_bytes"])

            saved_count += 1

        st.success(
            f"Saved {saved_count} correctly classified video(s). "
            f"Skipped {skipped_count} video(s)."
        )
        st.write(f"Folder: `{CORRECT_OUTPUT_DIR}`")

    st.caption(
        "A video is saved only when the selected actual class matches "
        "the model prediction. Confidence alone is not proof of correctness."
    )

else:
    st.write(
        "Upload videos above and click **Predict uploaded videos**."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()
st.caption(
    "Model: MobileNetV3-Small RGB (576) + MediaPipe Pose (132) "
    "+ BiGRU with temporal attention. Inference runs on CPU."
)
