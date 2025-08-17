import streamlit as st
import numpy as np
import librosa
import joblib
import os
from tensorflow.keras.models import load_model

# --- This MUST be the first Streamlit command ---
st.set_page_config(page_title="Voice Emotion Detection", layout="wide")

# --- Define File Paths ---
# Use os.path.join for compatibility across operating systems
MODEL_DIR = "Task_3_Voice_Emotion_Detection/saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model.h5")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

# --- Sanity Check: Ensure Model and Encoder Files Exist ---
if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
    st.error(f"Error: Missing model or encoder file.")
    st.error(f"Please make sure '{MODEL_PATH}' and '{ENCODER_PATH}' exist.")
    st.stop() # Stop the app if files are not found

# --- Caching Functions to Load Model and Encoder ---
# @st.cache_resource is used for non-serializable objects like models
@st.cache_resource
def load_prediction_model():
    model = load_model(MODEL_PATH)
    return model

# @st.cache_data is for serializable data like the label encoder
@st.cache_data
def load_label_encoder():
    le = joblib.load(ENCODER_PATH)
    return le

# --- Load the resources with a spinner for user feedback ---
with st.spinner("Loading AI model and resources..."):
    model = load_prediction_model()
    le = load_label_encoder()

# --- Feature Extraction Function ---
def extract_features(file):
    try:
        audio, sample_rate = librosa.load(file, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_processed = np.mean(mfccs.T, axis=0)
        return mfccs_processed
    except Exception as e:
        st.error(f"Error processing audio file: {e}")
        return None

# --- Main Streamlit App Interface ---
st.title("🎤 Voice Emotion Detection")
st.markdown("Upload a female voice note (.wav) and the model will predict the emotion.")
st.info("**Note:** This model is trained exclusively on the TESS dataset featuring female voices.")

uploaded_file = st.file_uploader("Choose a WAV file...", type="wav")

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')

    if st.button("Predict Emotion", use_container_width=True):
        with st.spinner("Analyzing voice..."):
            features = extract_features(uploaded_file)
            if features is not None:
                # Reshape features for the model
                features = np.expand_dims(features, axis=0)
                features = np.expand_dims(features, axis=2)

                # Make prediction
                prediction = model.predict(features)
                predicted_index = np.argmax(prediction, axis=1)[0]

                # Decode the prediction to a human-readable label
                predicted_emotion = le.inverse_transform([predicted_index])[0]

                st.success(f"### Predicted Emotion: **{predicted_emotion.capitalize()}**")