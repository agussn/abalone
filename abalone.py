import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load('model.pkl')

st.title("Prediksi Umur Abalone")

# Input form
sex = st.selectbox("Sex", options=['M', 'F', 'I'])
whole_weight = st.number_input("Whole Weight", min_value=0.0)
shucked_weight = st.number_input("Shucked Weight", min_value=0.0)
viscera_weight = st.number_input("Viscera Weight", min_value=0.0)
shell_weight = st.number_input("Shell Weight", min_value=0.0)

# Preprocess sex
sex_encoded = {'M': 0, 'F': 1, 'I': 2}[sex]

# Button to predict
if st.button("Prediksi Umur"):
    input_data = np.array([[sex_encoded, whole_weight, shucked_weight, viscera_weight, shell_weight]])
    prediction = model.predict(input_data)
    
    # Tambahkan 1,5 tahun
    umur_prediksi = prediction[0] + 1.5
    
    st.success(f"Prediksi umur abalone: {round(umur_prediksi, 2)} tahun")
