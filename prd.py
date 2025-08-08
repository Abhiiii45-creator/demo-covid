import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image
import streamlit as st
from PIL import Image
st.title("COVID-19 Pneumonia Detection")

def load_image():
    return load_model("D:/demo-covid/Data/covid_pneu_model.h5")
ml= load_image()
class_names = ["COVID-19", "Normal", "Pneumonia"]
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption='Uploaded Image.', use_column_width=True)
    img=img.resize((224,224))
    imgg=image.img_to_array(img)
    imgg=np.expand_dims(imgg,axis=0)/255.0
    predictions = ml.predict(imgg)
    ind=np.argmax(predictions[0])
    st.write(f"Prediction: {class_names[ind]}")
    