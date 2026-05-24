import streamlit as st
import cv2
import time
import os
import pandas as pd

import detect_video

UI_UPDATE_INTERVAL = 15
EVENTS_UPDATE_INTERVAL = 30

st.set_page_config(
    page_title="PPE Monitoring System",
    layout="wide"
)

# SIDEBAR
st.sidebar.title("System Control")

st.sidebar.markdown("---")

st.sidebar.write(f"Camera: {detect_video.CAMERA_NAME}")
st.sidebar.write("Model: YOLO PPE")
st.sidebar.write(f"Confidence Threshold: {detect_video.CONF_THRESHOLD}")
st.sidebar.write(f"IOU Threshold: {detect_video.IOU_THRESHOLD}")
st.sidebar.write(f"Frame Skip: {detect_video.FRAME_SKIP}")
st.sidebar.write(f"Image Size: {detect_video.IMG_SIZE}")

st.sidebar.markdown("---")

st.sidebar.success("System Online")

# HEADER
st.title("PPE Monitoring System")

# MAIN LAYOUT
left_col, right_col = st.columns([3, 1])

with left_col:

    video_placeholder = st.empty()

    st.markdown("---")

    st.subheader("Recent Events")

    events_table = st.empty()

with right_col:

    st.subheader("System Metrics")

    fps_text = st.empty()
    violations_text = st.empty()
    system_status = st.empty()

    st.markdown("---")

    st.subheader("Latest Evidence")

    evidence_placeholder = st.empty()

cap = cv2.VideoCapture(detect_video.VIDEO_PATH)

prev_time = time.time()

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % detect_video.FRAME_SKIP != 0:
        continue

    current_time = time.time()

    fps_display = 1 / (current_time - prev_time)

    prev_time = current_time

    frame, violations, status_text, status_color = detect_video.process_frame(
        frame, current_time
    )

    # RESIZE PARA DASHBOARD
    frame = cv2.resize(frame, (1280, 720))

    # RGB CONVERSION
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # VIDEO
    video_placeholder.image(
        frame_rgb,
        channels="RGB",
        width="stretch"
    )

    # UPDATE UI CONTROLADO
    if frame_count % UI_UPDATE_INTERVAL == 0:

        fps_text.metric(
            "FPS",
            f"{fps_display:.1f}"
        )

        violations_text.metric(
            "Violations",
            violations
        )

        system_status.metric(
            "System Status",
            status_text
        )

    # UPDATE EVIDENCE CONTROLADO
    if frame_count % EVENTS_UPDATE_INTERVAL == 0:

        if (
            detect_video.latest_evidence_path
            and os.path.exists(detect_video.latest_evidence_path)
        ):

            evidence_placeholder.image(
                detect_video.latest_evidence_path,
                caption="Latest Violation",
                width="stretch"
            )

        # EVENTS TABLE
        if len(detect_video.event_history) > 0:

            events_df = pd.DataFrame(detect_video.event_history)

            events_table.dataframe(
                events_df,
                width="stretch",
                hide_index=True
            )

cap.release()