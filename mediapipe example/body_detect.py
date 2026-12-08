"""使用 MediaPipe Tasks Pose Landmarker 偵測圖片中的人體骨架。"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import Request, urlopen

import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarksConnections


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = Path.home() / ".mediapipe" / "pose_landmarker_lite.task"
POSE_CONNECTIONS = tuple(
    (connection.start, connection.end)
    for connection in PoseLandmarksConnections.POSE_LANDMARKS
)
SUPPORTED_IMAGE_TYPES = ("jpg", "jpeg", "png", "webp", "bmp")


def ensure_pose_model() -> Path:
    """取得 Pose Landmarker 模型；第一次執行時下載並快取到使用者目錄。"""
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        request = Request(MODEL_URL, headers={"User-Agent": "Streamlit-PoseLandmarker"})
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=MODEL_PATH.parent, prefix="pose_landmarker_", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                shutil.copyfileobj(response, temporary_file)

        if temporary_path.stat().st_size == 0:
            raise RuntimeError("下載的模型檔案是空的。")

        temporary_path.replace(MODEL_PATH)
        return MODEL_PATH
    except Exception as error:
        raise RuntimeError(
            "無法下載人體骨架模型。請確認網路連線可存取 Google 模型檔案後再試。"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@st.cache_resource(show_spinner=False)
def create_pose_landmarker(model_path: str) -> mp.tasks.vision.PoseLandmarker:
    """建立可重複使用的新版 MediaPipe Pose Landmarker。"""
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=5,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def is_visible(landmark: Any) -> bool:
    """略過可信度過低的關節點，避免把不可靠的點連成骨架。"""
    for attribute in ("visibility", "presence"):
        confidence = getattr(landmark, attribute, None)
        if confidence is not None and confidence < 0.35:
            return False
    return True


def draw_pose_landmarks(
    image: Image.Image, poses: list[list[Any]]
) -> Image.Image:
    """將姿勢關節點與連線繪製到圖片副本上。"""
    output = image.copy()
    draw = ImageDraw.Draw(output)
    width, height = output.size
    line_width = max(2, min(width, height) // 180)
    joint_radius = max(3, min(width, height) // 110)

    for landmarks in poses:
        points = [
            (round(landmark.x * (width - 1)), round(landmark.y * (height - 1)))
            for landmark in landmarks
        ]

        for start, end in POSE_CONNECTIONS:
            if (
                start < len(points)
                and end < len(points)
                and is_visible(landmarks[start])
                and is_visible(landmarks[end])
            ):
                draw.line(
                    (points[start], points[end]),
                    fill=(35, 210, 190),
                    width=line_width,
                )

        for index, (x, y) in enumerate(points):
            if is_visible(landmarks[index]):
                draw.ellipse(
                    (
                        x - joint_radius,
                        y - joint_radius,
                        x + joint_radius,
                        y + joint_radius,
                    ),
                    fill=(255, 145, 77),
                    outline=(255, 255, 255),
                    width=max(1, line_width // 2),
                )

    return output


def detect_poses(image: Image.Image) -> list[list[Any]]:
    """呼叫 MediaPipe Tasks 的圖片模式進行人體姿勢偵測。"""
    landmarker = create_pose_landmarker(str(ensure_pose_model()))
    image_data = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_data)
    result = landmarker.detect(mp_image)
    return result.pose_landmarks


def load_uploaded_image(uploaded_file: BinaryIO) -> Image.Image:
    """載入圖片並套用 EXIF 方向，確保顯示與偵測方向一致。"""
    with Image.open(uploaded_file) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def main() -> None:
    st.set_page_config(page_title="人體骨架偵測", page_icon="🧍", layout="wide")
    st.title("人體骨架偵測")
    st.caption("載入一張圖片，使用 MediaPipe Pose Landmarker 偵測並疊加人體骨架。")

    uploaded_file = st.file_uploader(
        "載入圖片",
        type=SUPPORTED_IMAGE_TYPES,
        help="選擇一張 JPG、PNG、WebP 或 BMP 圖片。",
    )

    original_image: Image.Image | None = None
    result_image: Image.Image | None = None
    pose_count = 0
    error_message: str | None = None

    if uploaded_file is not None:
        try:
            original_image = load_uploaded_image(uploaded_file)
        except (UnidentifiedImageError, OSError, ValueError) as error:
            error_message = f"無法讀取這張圖片：{error}"

        if original_image is not None:
            result_image = original_image.copy()
            try:
                with st.spinner("正在偵測人體骨架…"):
                    poses = detect_poses(original_image)
                    pose_count = len(poses)
                    if poses:
                        result_image = draw_pose_landmarks(original_image, poses)
            except Exception as error:  # 顯示模型下載或偵測錯誤，不中斷圖片版面。
                error_message = f"人體骨架偵測失敗：{error}"

    st.divider()
    left_column, right_column = st.columns(2, gap="large")

    with left_column:
        st.subheader("原始圖片")
        if original_image is not None:
            st.image(original_image, use_container_width=True)
        else:
            st.info("請先按「載入圖片」選擇一張圖片。")

    with right_column:
        st.subheader("人體骨架偵測結果")
        if result_image is not None:
            st.image(result_image, use_container_width=True)
        else:
            st.info("偵測結果會顯示在這裡。")

    if error_message:
        st.error(error_message)
    elif original_image is not None:
        if pose_count:
            st.success(f"完成偵測，共找到 {pose_count} 個人體姿勢。")
        else:
            st.info("沒有偵測到人體；右側顯示原始圖片。")


if __name__ == "__main__":
    main()
