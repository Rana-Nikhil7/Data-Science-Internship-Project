import streamlit as st
import subprocess
import sys
import os

st.set_page_config(page_title="Internship Project Hub", layout="centered")

st.title("Nikhil Rana - Internship Projects")
st.write("Select a project to launch from the options below.")

# Get the python executable from the current environment to run subprocesses
# This ensures it uses the python from the venv that's running the main app
python_executable = sys.executable

st.header("Task 2: Drowsiness Detection")
st.write("Detects awake and sleeping individuals in real-time and predicts their age.")
if st.button("Launch Drowsiness Detection App", use_container_width=True):
    st.info("Launching Drowsiness Detection... Please check for a new window or tab.")
    # Path to the app script for Task 2
    app_path = os.path.join("Task_2_Drowsiness_Detection", "app.py")
    subprocess.Popen([python_executable, "-m", "streamlit", "run", app_path])

st.header("Task 3: Voice Emotion Detection")
st.write("Analyzes female voice notes to detect emotions like happiness, sadness, and anger.")
if st.button("Launch Voice Emotion Detection App", use_container_width=True):
    st.info("Launching Voice Emotion Detection... Please check for a new window or tab.")
    # Path to the app script for Task 3
    app_path = os.path.join("Task_3_Voice_Emotion_Detection", "app.py")
    subprocess.Popen([python_executable, "-m", "streamlit", "run", app_path])

st.markdown("---")
st.header("Task 1: Age Detection")
st.write("This was a model training task without a graphical user interface (GUI). The training notebook and saved model are available in the `Task_1_Age_Detection` folder.")