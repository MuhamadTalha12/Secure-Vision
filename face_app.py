import streamlit as st
import cv2
import os
from datetime import datetime
from PIL import Image
from ultralytics import YOLO
import numpy as np
import face_recognition
import simpleaudio as sa
import pandas as pd
import google.generativeai as genai

# === CONFIGURATION ===
st.set_page_config(page_title="👁️‍🗨️ SecureVision - Real-Time Face Detection", layout="wide")
MODEL_PATH = "FYP/face_detection.pt"
SAVE_DIR = "FYP/captured_faces"
ALERT_SOUND = r"C:\Users\Leo\Desktop\Curr Study\AI_Course\FYP\Shutter.wav"
os.makedirs(SAVE_DIR, exist_ok=True)

# === GEMINI SETUP ===
GEMINI_API_KEY = "AIzaSyAzTruaZJ4avtK40DSCA_ROWMCVGya7BUQ"
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(model_name="gemini-1.5-flash")

# === LOGGING SETUP ===
if "chat_logs" not in st.session_state:
    st.session_state.chat_logs = []

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

face_model = load_model()

def play_alert():
    try:
        wave_obj = sa.WaveObject.from_wave_file(ALERT_SOUND)
        play_obj = wave_obj.play()
    except Exception as e:
        print("Audio playback failed:", e)

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def is_duplicate_face(new_encoding, existing_encodings, threshold=0.6):
    if not existing_encodings:
        return False
    distances = face_recognition.face_distance(existing_encodings, new_encoding)
    return any(dist < threshold for dist in distances)

# === SESSION STATE ===
for key in ['captured_faces', 'prev_boxes', 'face_encodings']:
    if key not in st.session_state:
        st.session_state[key] = []

if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False

# === HEADER ===
st.markdown("""
    <div style="text-align: center; margin-top: -40px;">
        <h1 style="color:#2F4F4F; font-size: 48px;">👁️‍🗨️ SecureVision</h1>
        <h4 style="color:#808080;">Real-Time Face Detection & Intruder Alert System</h4>
        <p style="color:#444;">Empowering surveillance with intelligent face capture, duplicate detection, and alerting.</p>
    </div>
""", unsafe_allow_html=True)

st.divider()

# === STREAMLIT COLUMNS ===
col1, col2 = st.columns([3, 2])
webcam_placeholder = col1.empty()
faces_placeholder = col2.empty()

col3, col4 = st.columns([1, 1])
with col3:
    if not st.session_state.camera_running:
        if st.button("▶ Start Camera"):
            st.session_state.camera_running = True
with col4:
    if st.session_state.camera_running:
        if st.button("■ Stop Camera"):
            st.session_state.camera_running = False

# === CAMERA LOOP ===
if st.session_state.camera_running:
    cap = cv2.VideoCapture(0)

    while st.session_state.camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        results = face_model(frame)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int) if results[0].boxes is not None else []
        confs = results[0].boxes.conf.cpu().numpy() if results[0].boxes is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            conf = confs[i] if i < len(confs) else 0
            label = f"{conf:.2f}"

            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            is_duplicate = any(iou(box, prev_box) > 0.5 for prev_box in st.session_state['prev_boxes'])

            if not is_duplicate:
                h, w, _ = frame.shape
                pad_x = int((x2 - x1) * 0.2)
                pad_y = int((y2 - y1) * 0.3)
                x1_crop, y1_crop = max(x1 - pad_x, 0), max(y1 - pad_y, 0)
                x2_crop, y2_crop = min(x2 + pad_x, w), min(y2 + pad_y, h)
                face_crop = frame[y1_crop:y2_crop, x1_crop:x2_crop].copy()

                if face_crop.size == 0:
                    continue

                rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb_crop)
                if not encodings:
                    continue

                face_encoding = encodings[0]
                if not is_duplicate_face(face_encoding, st.session_state.face_encodings):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    filename = f"face_{timestamp}_{i}.jpg"
                    filepath = os.path.join(SAVE_DIR, filename)
                    cv2.imwrite(filepath, frame)

                    st.session_state.face_encodings.append(face_encoding)
                    pil_face = Image.fromarray(rgb_crop)

                    # ...existing code...
                    prompt = (
                        "Look at this face and write a short, well-structured paragraph describing the person's appearance and facial expression. "
                        "Focus on the mood, emotion, and any notable features, but do not mention age or gender."
                    )
                    response = model.generate_content([pil_face, prompt])
                    description = response.text.strip()
                    # ...existing code...
                    st.session_state.captured_faces.append({
                        'face_img': pil_face,
                        'full_path': filepath,
                        'description': description
                    })

                    st.session_state.prev_boxes.append([x1, y1, x2, y2])
                    play_alert()

        webcam_placeholder.image(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB), channels="RGB", caption="🔴 Live Feed")

        with faces_placeholder.container():
            st.markdown("### 👥 Captured Faces", unsafe_allow_html=True)
            if st.session_state.captured_faces:
                cols = st.columns(2)
                for idx, face_info in enumerate(reversed(st.session_state.captured_faces[-6:])):
                    with cols[idx % 2]:
                        st.image(face_info['face_img'], width=180, caption="Captured Face")
                        st.markdown(
                            f"""
                            <div style="
                                display: flex;
                                align-items: center;
                                justify-content: center;
                                width: 180px;
                                min-height: 120px;
                                margin-top: -10px;
                                margin-bottom: 18px;
                                background: linear-gradient(135deg, #e0eafc 0%, #cfdef3 100%);
                                border-radius: 12px;
                                box-shadow: 0 2px 8px rgba(47,128,237,0.08);
                                border: 1.5px solid #2F80ED22;
                                padding: 12px 10px 12px 10px;
                            ">
                                <div style="width:100%;">
                                    <span style="font-size:22px; color:#2F80ED;">📝</span>
                                    <span style="font-weight:600; color:#2F4F4F;"> Description:</span>
                                    <div style="margin-top:6px; color:#222; font-size:15px; line-height:1.5;">
                                        {face_info['description']}
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                # Add a little spacing between columns for better alignment
                st.markdown(
                    """
                    <style>
                    .element-container:has(img[alt="Captured Face"]) {
                        margin-bottom: 0px !important;
                    }
                    </style>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.info("No faces captured yet.")

    cap.release()
    webcam_placeholder.empty()

# === EXPORT LOGS ===
st.divider()
st.markdown("### 🗂️ Export Descriptions")

EXPORT_DIR = r"C:\Users\Leo\Desktop\Curr Study\AI_Course\FYP"

if st.button("📤 Export Logs to Excel"):
    if st.session_state.captured_faces:
        data = [{
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "File": os.path.basename(face['full_path']),
            "Description": face['description']
        } for face in st.session_state.captured_faces]
        df = pd.DataFrame(data)
        log_filename = f"SecureVision_Descriptions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        log_filepath = os.path.join(EXPORT_DIR, log_filename)
        df.to_excel(log_filepath, index=False)
        st.success(f"Descriptions saved as {log_filepath}")
    else:
        st.warning("No face data to export.")

# === ABOUT US & FAQ ===
col_about, col_faq = st.columns([1, 1])

with col_about:
    st.markdown("## ℹ️ About Us")
    st.markdown("""
    **SecureVision** is a real-time face detection and intruder alert system developed as a Final Year Project (FYP).  
    Leveraging YOLO for detection and Streamlit for the interface, it captures unique faces and sounds alerts for intruders.
    
    **Developed by:**  
    - Muhammad Talha (Leo 💸)
    """)

with col_faq:
    st.markdown("<h3 style='margin-top:0px;'>❓ FAQ</h3>", unsafe_allow_html=True)
    with st.expander("What is SecureVision?"):
        st.write("It’s a real-time face detection and alert system using YOLO + Streamlit.")
    with st.expander("Does it store data online?"):
        st.write("No. All images and logs are saved locally.")
    with st.expander("What is Gemini used for?"):
        st.write("It describes each detected face using AI (age, expression, gender, etc.).")
