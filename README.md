Plant Disease Prediction Web Application

This project is a web application that predicts plant leaf diseases using a deep learning model. 
The user uploads an image of a leaf, and the system identifies the plant and the disease.

Features
- Upload a leaf image
- Predict plant name and disease
- Display prediction confidence

Technologies Used
- Python
- TensorFlow / Keras
- Streamlit

How It Works
- The uploaded image is resized and normalized
- The image is passed to a trained CNN model
- The model predicts the class of the image
- The predicted class is converted into plant and disease name

How to Run the Project
- Install required libraries:
  pip install -r requirements.txt
- Run the application:
  streamlit run app.py

Note
- The trained model file (.h5) is not included due to GitHub size limits


