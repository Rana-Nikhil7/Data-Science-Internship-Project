AI-Powered Monitoring and Analysis Suite
This repository contains the final project for the NULLCLASS Internship program, developed by Nikhil Rana. It is an integrated suite of three distinct machine learning applications, accessible through a central Streamlit hub. The project showcases skills in computer vision, audio processing, and deep learning model implementation.

🚀 Features
Central Hub: A main Streamlit application (main_app.py) to launch all individual task modules.

Task 1: Age Detection Model: A fine-tuned CNN for age prediction (backend model, no GUI).

Task 2: Drowsiness Detection: A real-time application to detect driver drowsiness from a webcam, image, or video file. It highlights sleeping individuals in red and predicts their age.

Task 3: Voice Emotion Detection: An application that analyzes female voice recordings (.wav files) to classify the emotion being expressed.

📂 Project Structure
The repository is organized into separate folders for each task, ensuring modularity and clarity.

Nikhil_Rana_Nullclass_Internship/
├── main_app.py              # The main launcher application
├── requirements.txt         # All project dependencies
├── internship_report.pdf    # Detailed internship report
├── README.md                # This file
│
├── Task_1_Age_Detection/
│   ├── Age_Detection_Training.ipynb
│   └── saved_model/
│
├── Task_2_Drowsiness_Detection/
│   ├── app.py
│   ├── Drowsiness_Detection_Training.ipynb
│   └── models/
│
└── Task_3_Voice_Emotion_Detection/
    ├── app.py
    ├── Voice_Emotion_Training.ipynb
    └── saved_model/

🧠 Models
All trained model weights and necessary files (.h5, .dat, .onnx, .pkl) are too large for GitHub and are hosted on Google Drive.

Please download all model files from the link below and place them in their corresponding project folders as shown in the structure above.

Link: https://drive.google.com/drive/folders/1Nt80ZsUFxO2cKb4oB2ljciHcR9yEhkO-?usp=sharing

🛠️ Setup and Installation
To set up and run this project locally, please follow these steps.

1. Prerequisites

Python 3.9+

pip and venv

2. Clone the Repository

git clone <https://github.com/Rana-Nikhil7/Data-Science-Internship-Project.git>
cd Nikhil_Rana_Nullclass_Internship

3. Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment to manage dependencies.

# Create the virtual environment
python3 -m venv venv

# Activate it (on macOS/Linux)
source venv/bin/activate

# Or on Windows
# venv\Scripts\activate

4. Install Dependencies

Install all the required packages using the requirements.txt file.

pip install -r requirements.txt

▶️ How to Run
After setting up the environment and downloading the models, you can run the main application hub.

Make sure you are in the root project directory (Nikhil_Rana_Nullclass_Internship/).

Ensure your virtual environment is activated.

Run the following command in your terminal:

streamlit run main_app.py

This will launch the central hub in your web browser. From there, you can launch the Drowsiness Detection and Voice Emotion Detection applications.

💻 Technologies Used
Backend: Python

Deep Learning: TensorFlow, Keras

Computer Vision: OpenCV, Dlib

Audio Processing: Librosa

GUI: Streamlit

Data Handling: NumPy, Pandas, Scikit-learn

👨‍💻 Author
Nikhil Rana

