import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

st.set_page_config(page_title="Car Detection App", layout="centered")
st.title("Car Detection")

# Load the model
@st.cache_resource
def load_model():
    return YOLO("car_detection_model.pt")  # Ensure this file is in the same directory or provide the full path
model = load_model()

# Image uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        results = model(tmp.name)

    # Plot and show results
    for r in results:
        res_plotted = r.plot()  # Annotated image in numpy format
        st.image(res_plotted, caption="Detected Cars", use_column_width=True)

    st.success("Detection complete!")

