import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
import dlib
from scipy.spatial import distance as dist
import os
import av
import tempfile

# --- Backend DrowsinessProcessor Class ---
class DrowsinessProcessor:
    def __init__(self, yunet_model_path, landmark_model_path, age_model_path, drowsiness_model_path):
        self.face_net = cv2.FaceDetectorYN.create(yunet_model_path, "", (0, 0))
        self.face_net.setScoreThreshold(0.6)
        self.face_net.setNMSThreshold(0.3)
        self.face_net.setTopK(5000)
        self.landmark_predictor = dlib.shape_predictor(landmark_model_path)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.age_model = load_model(age_model_path)
        self.drowsiness_model = load_model(drowsiness_model_path)

        self.AGE_BUCKETS = ["0-24", "25-49", "50-74", "75-99", "100+"]
        self.AGE_INPUT_SHAPE = (224, 224)
        self.DROWSINESS_INPUT_SHAPE = (100, 100)
        self.EAR_THRESHOLD = 0.25
        self.MAX_ANGLE_FOR_EAR_WEIGHT = 30.0

    @staticmethod
    def _calculate_ear(eye_pts):
        A = dist.euclidean(eye_pts[1], eye_pts[5])
        B = dist.euclidean(eye_pts[2], eye_pts[4])
        C = dist.euclidean(eye_pts[0], eye_pts[3])
        if C == 0:
            return 0.3
        return (A + B) / (2.0 * C)

    def _get_preprocessed_face_for_ai(self, frame, landmarks):
        left_eye_pts = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)])
        right_eye_pts = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)])
        left_eye_center = left_eye_pts.mean(axis=0)
        right_eye_center = right_eye_pts.mean(axis=0)
        dY = right_eye_center[1] - left_eye_center[1]
        dX = right_eye_center[0] - left_eye_center[0]
        angle = np.degrees(np.arctan2(dY, dX))
        eyes_center = (float((left_eye_center[0] + right_eye_center[0]) / 2), float((left_eye_center[1] + right_eye_center[1]) / 2))
        M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        (h, w) = frame.shape[:2]
        aligned_frame = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_CUBIC)
        return aligned_frame

    @staticmethod
    def preprocess_input_vggface(x):
        x_temp = np.copy(x).astype('float64')
        x_temp[..., 0] -= 91.4953
        x_temp[..., 1] -= 103.8827
        x_temp[..., 2] -= 131.0912
        return x_temp

    def process_frame(self, frame):
        (h, w) = frame.shape[:2]
        self.face_net.setInputSize((w, h))
        detections = self.face_net.detect(frame)
        faces = detections[1]
        alert_info = {"sleeping_people": 0, "ages": []}

        if faces is not None:
            for face in faces:
                box = list(map(int, face[:4]))
                (startX, startY, width, height) = box
                endX, endY = startX + width, startY + height
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w - 1, endX), min(h - 1, endY)
                face_roi = frame[startY:endY, startX:endX]
                if face_roi.size == 0:
                    continue

                try:
                    dlib_rect = dlib.rectangle(left=startX, top=startY, right=endX, bottom=endY)
                    landmarks = self.landmark_predictor(frame, dlib_rect)
                    left_eye_pts = np.array([(landmarks.part(j).x, landmarks.part(j).y) for j in range(36, 42)])
                    right_eye_pts = np.array([(landmarks.part(j).x, landmarks.part(j).y) for j in range(42, 48)])
                    
                    left_ear = self._calculate_ear(left_eye_pts)
                    right_ear = self._calculate_ear(right_eye_pts)
                    avg_ear = (left_ear + right_ear) / 2.0

                    aligned_frame = self._get_preprocessed_face_for_ai(frame, landmarks)
                    aligned_face_roi = aligned_frame[startY:endY, startX:endX]
                    if aligned_face_roi.size == 0:
                        continue
                    gray_aligned = cv2.cvtColor(aligned_face_roi, cv2.COLOR_BGR2GRAY)
                    clahe_face = self.clahe.apply(gray_aligned)
                    face_for_ai = cv2.cvtColor(clahe_face, cv2.COLOR_GRAY2BGR)
                    face_resized = cv2.resize(face_for_ai, self.DROWSINESS_INPUT_SHAPE)
                    face_resized = face_resized.astype("float") / 255.0
                    face_resized = np.expand_dims(face_resized, axis=0)
                    ai_confidence_awake = self.drowsiness_model.predict(face_resized, verbose=0)[0][0]

                    dY = right_eye_pts.mean(axis=0)[1] - left_eye_pts.mean(axis=0)[1]
                    dX = right_eye_pts.mean(axis=0)[0] - left_eye_pts.mean(axis=0)[0]
                    angle = np.degrees(np.arctan2(dY, dX))

                except Exception:
                    continue

                ear_score_awake = 1.0 if avg_ear > self.EAR_THRESHOLD else 0.0
                weight_for_ear = max(0, 1.0 - (abs(angle) / self.MAX_ANGLE_FOR_EAR_WEIGHT))
                weight_for_ai = 1.0 - weight_for_ear
                final_awake_score = (ear_score_awake * weight_for_ear) + (ai_confidence_awake * weight_for_ai)
                drowsiness_label = "Awake" if final_awake_score > 0.5 else "Sleeping"
                
                if drowsiness_label == "Sleeping":
                    alert_info["sleeping_people"] += 1
                    if face_roi.size > 0:
                        age_face = cv2.resize(face_roi, self.AGE_INPUT_SHAPE)
                        age_face_processed = self.preprocess_input_vggface(age_face)
                        age_face_processed = np.expand_dims(age_face_processed, axis=0)
                        age_preds = self.age_model.predict(age_face_processed, verbose=0)
                        age = self.AGE_BUCKETS[age_preds[0].argmax()]
                        alert_info["ages"].append(age)
                        display_text = f"Sleeping, Age: {age}"
                    color = (0, 0, 255)
                else:
                    display_text = "Awake"
                    color = (0, 255, 0)
                
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
                cv2.putText(frame, display_text, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame, alert_info

@st.cache_resource
def load_all_models():
    return DrowsinessProcessor(
        yunet_model_path="Task_2_Drowsiness_Detection/saved_model/face_detection_yunet_2023mar.onnx",
        landmark_model_path="Task_2_Drowsiness_Detection/saved_model/shape_predictor_68_face_landmarks.dat",
        age_model_path="Task_2_Drowsiness_Detection/saved_model/age_detection_final_model.h5",
        drowsiness_model_path="Task_2_Drowsiness_Detection/saved_model/best_drowsiness_model_finetuned.h5"
    )

class VideoProcessor(VideoTransformerBase):
    def __init__(self, processor):
        self.processor = processor
        self.alert_info = {"sleeping_people": 0, "ages": []}

    def recv(self, frame):
        frm = frame.to_ndarray(format="bgr24")
        processed_frame, alert_info = self.processor.process_frame(frm)
        self.alert_info = alert_info
        return av.VideoFrame.from_ndarray(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), format="rgb24")

def main():
    st.set_page_config(page_title="Drowsiness Detection System", layout="wide")
    st.title("👨‍✈️ Drowsiness Detection System")
    try:
        processor = load_all_models()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

    st.sidebar.header("Controls")
    app_mode = st.sidebar.selectbox("Choose the App Mode", ["About", "Run on Image", "Run on Webcam", "Run on Video"])
    
    if app_mode == "About":
        st.markdown("""
            ### Hybrid EAR + AI Drowsiness Detection with Age Prediction
            This application combines **traditional eye-aspect-ratio (EAR)** techniques with a **deep learning AI model** 
            to provide highly accurate drowsiness detection.

            #### Features:
            - **Face Detection:** Uses YuNet model for fast and accurate face localization.
            - **Eye Landmark Detection:** Powered by Dlib’s 68-point shape predictor to extract precise eye coordinates.
            - **Drowsiness Detection:** A hybrid approach blending:
                1. **EAR Method** – Measures eyelid openness for quick detection.
                2. **AI Classification** – CNN-based model trained on eye states.
            - **Age Prediction:** Predicts the age range of detected sleeping individuals using a VGGFace-based model.
            - **Multiple Modes:** Works on static images, webcam feed, and uploaded videos.

            #### How It Works:
            1. Detects faces and facial landmarks.
            2. Measures eye openness and head tilt.
            3. Processes the face through an AI classifier for confirmation.
            4. Predicts age if the person is detected as sleeping.
            5. Highlights awake individuals in **green** and sleeping ones in **red**.

            🚀 This system can be useful for:
            - **Driver monitoring systems**
            - **Workplace safety checks**
            - **Surveillance applications**
        """)
    
    elif app_mode == "Run on Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Original Image")
            with st.spinner("Analyzing..."):
                processed_image, alert_info = processor.process_frame(frame.copy())
            with col2:
                st.image(processed_image, channels="BGR", caption="Processed Image")
            if alert_info["sleeping_people"] > 0:
                st.warning(f"🚨 {alert_info['sleeping_people']} sleeping person(s). Ages: {', '.join(alert_info['ages'])}")
            else:
                st.success("✅ Everyone appears awake.")
    
    elif app_mode == "Run on Webcam":
        st.info("Webcam feed will start below.")
        ctx = webrtc_streamer(
            key="drowsiness-detection",
            mode=WebRtcMode.SENDRECV,
            video_transformer_factory=lambda: VideoProcessor(processor),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        if ctx.video_transformer:
            alert_info = ctx.video_transformer.alert_info
            if alert_info["sleeping_people"] > 0:
                st.warning(f"🚨 {alert_info['sleeping_people']} sleeping person(s). Ages: {', '.join(alert_info['ages'])}")
            else:
                st.success("✅ Everyone appears awake.")
    
    elif app_mode == "Run on Video":
        video_file = st.file_uploader("Upload a video...", type=["mp4", "avi", "mov"])
        if video_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(video_file.read())
            cap = cv2.VideoCapture(tfile.name)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_path = "processed_video.mp4"
            out = cv2.VideoWriter(out_path, fourcc, cap.get(cv2.CAP_PROP_FPS),
                                  (int(cap.get(3)), int(cap.get(4))))
            stframe = st.empty()
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                processed_frame, _ = processor.process_frame(frame)
                out.write(processed_frame)
                stframe.image(processed_frame, channels="BGR")
            cap.release()
            out.release()
            with open(out_path, "rb") as f:
                st.download_button("Download Processed Video", f, file_name="processed_video.mp4")

if __name__ == "__main__":
    main()
