
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import tempfile
import os
from collections import Counter


st.set_page_config(
    page_title="WindGuard AI",
    page_icon="🌬️",
    layout="wide"
)



st.markdown("""
<style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        color: #9CA3AF;
        font-size: 1.05rem;
        margin-top: 0;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.15);
        padding: 15px;
        border-radius: 12px;
    }

    .footer {
        text-align: center;
        color: gray;
        padding: 25px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)




BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "YOLO26s_V9" / "weights" / "best.pt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()


st.markdown(
    '<p class="main-title">🌬️ WindGuard AI</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'AI-Powered Wind Turbine Defect Detection System'
    '</p>',
    unsafe_allow_html=True
)

st.divider()

st.sidebar.title("⚙️ Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

st.sidebar.caption(
    "Higher confidence thresholds produce fewer, "
    "more selective detections."
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("**Architecture:** YOLO26s")
st.sidebar.write("**Task:** Object Detection")
st.sidebar.write("**Classes:** 4")

for class_name in model.names.values():
    st.sidebar.write(f"• {class_name.capitalize()}")

st.sidebar.divider()

st.sidebar.caption(
    "WindGuard AI | Computer Vision Project"
)


def get_detection_data(results):

    detections = []

    for box in results.boxes:

        class_id = int(box.cls[0])
        class_name = results.names[class_id]
        conf = float(box.conf[0])

        detections.append({
            "Defect": class_name.capitalize(),
            "Confidence": round(conf, 4)
        })

    return detections


def display_summary(detections):

    if not detections:
        st.info("No defects detected.")
        return

    counts = Counter(
        item["Defect"] for item in detections
    )

    st.markdown("### Detection Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Detections", len(detections))

    with col2:
        st.metric("Defect Classes Found", len(counts))

    st.markdown("#### Defect Distribution")

    metric_columns = st.columns(4)

    all_classes = [
        "Damage",
        "Dirt",
        "Erosion",
        "Pollution"
    ]

    for index, class_name in enumerate(all_classes):

        with metric_columns[index]:
            st.metric(
                class_name,
                counts.get(class_name, 0)
            )

    st.markdown("#### Individual Predictions")

    df = pd.DataFrame(detections)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


mode = st.radio(
    "Choose Detection Mode",
    ["🖼️ Image Detection", "🎥 Video Detection"],
    horizontal=True
)

st.divider()


# IMAGE DETECTION


if mode == "🖼️ Image Detection":

    st.markdown("## Image Defect Detection")

    st.write(
        "Upload a wind turbine image to identify "
        "potential defects."
    )

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.markdown("### Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]

                annotated_image = result.plot()

                detections = get_detection_data(result)

            st.success("Image analysis completed!")

            st.markdown("### Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Original Image**")
                st.image(
                    image,
                    use_container_width=True
                )

            with col2:
                st.markdown("**Detected Defects**")
                st.image(
                    annotated_image,
                    channels="BGR",
                    use_container_width=True
                )

            # Download annotated image

            success, encoded_image = cv2.imencode(
                ".jpg",
                annotated_image
            )

            if success:

                st.download_button(
                    "⬇️ Download Annotated Image",
                    data=encoded_image.tobytes(),
                    file_name="windguard_detection.jpg",
                    mime="image/jpeg"
                )

            display_summary(detections)


# VIDEO DETECTION

elif mode == "🎥 Video Detection":

    st.markdown("## Video Defect Detection")

    st.write(
        "Upload a wind turbine video to analyze "
        "defects frame by frame."
    )

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "🎬 Analyze Video",
            type="primary",
            use_container_width=True
        ):

            with tempfile.TemporaryDirectory() as temp_dir:

                input_path = os.path.join(
                    temp_dir,
                    uploaded_video.name
                )

                output_path = os.path.join(
                    temp_dir,
                    "windguard_output.mp4"
                )

                with open(input_path, "wb") as f:
                    f.write(uploaded_video.getvalue())

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error("Unable to open this video.")

                else:

                    fps = cap.get(cv2.CAP_PROP_FPS)
                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )
                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    if fps <= 0:
                        fps = 25.0

                    if width <= 0 or height <= 0:
                        cap.release()
                        st.error("Invalid video dimensions.")
                        st.stop()

                    fourcc = cv2.VideoWriter_fourcc(
                        *"mp4v"
                    )

                    writer = cv2.VideoWriter(
                        output_path,
                        fourcc,
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():

                        cap.release()
                        st.error(
                            "Unable to create the output video."
                        )
                        st.stop()

                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    video_detections = []

                    frame_number = 0

                    with st.spinner(
                        "Processing video frames..."
                    ):

                        while True:

                            ret, frame = cap.read()

                            if not ret:
                                break

                            results = model.predict(
                                source=frame,
                                conf=confidence,
                                verbose=False
                            )

                            result = results[0]

                            annotated_frame = result.plot()

                            writer.write(annotated_frame)

                            video_detections.extend(
                                get_detection_data(result)
                            )

                            frame_number += 1

                            if total_frames > 0:

                                progress = min(
                                    frame_number / total_frames,
                                    1.0
                                )

                                progress_bar.progress(progress)

                            status_text.write(
                                f"Processed {frame_number} frames"
                            )

                    cap.release()
                    writer.release()

                    if os.path.exists(output_path):

                        with open(output_path, "rb") as f:
                            video_bytes = f.read()

                        st.success(
                            "Video analysis completed!"
                        )

                        st.markdown("### Annotated Video")

                        st.video(video_bytes)

                        st.download_button(
                            "⬇️ Download Analyzed Video",
                            data=video_bytes,
                            file_name="windguard_analyzed.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )

                        st.markdown("### Video Statistics")

                        st.metric(
                            "Frames Processed",
                            frame_number
                        )

                        st.metric(
                            "Total Detections",
                            len(video_detections)
                        )

                        display_summary(video_detections)

                    else:

                        st.error(
                            "The output video could not be generated."
                        )


# FOOTER

st.divider()

st.markdown(
    """
    <div class="footer">
        WindGuard AI | YOLO26s Wind Turbine Defect Detection
        <br>
        Built with Python, Ultralytics and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
