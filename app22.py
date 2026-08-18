import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Page configuration
st.set_page_config(page_title="Livestock Classifier", page_icon="🐄", layout="centered")

# Load model (cached so it only loads once)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cattle_buffalo_classifier.keras")

model = load_model()
class_names = ['BUFFALO', 'CATTLE']

# UI Header
st.title("🐄 Livestock Classifier: Cattle vs. Buffalo")
st.write("Upload an image of a cow or buffalo to classify it instantly.")

# File uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    img_batch = np.expand_dims(img_array, axis=0)

    # Predict
    with st.spinner("Analyzing image..."):
        prediction = model.predict(img_batch)[0][0]

    # Process and display output
    if prediction < 0.5:
        label = class_names[0]
        confidence = (1 - prediction) * 100
    else:
        label = class_names[1]
        confidence = prediction * 100

    st.success(f"**Prediction:** {label}")
    st.info(f"**Confidence Score:** {confidence:.2f}%")