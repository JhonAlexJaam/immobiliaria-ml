import streamlit as st
import joblib
import numpy as np
import base64

st.set_page_config(page_title="Inmobiliaria ML", layout="centered")

def get_base64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

img = get_base64("assets/fondo.png")

# CSS
st.markdown(f"""
<style>
.stApp {{
    background: linear-gradient(rgba(15, 23, 42, 0.78), rgba(15, 23, 42, 0.78)),
                url("data:image/jpg;base64,{img}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

h1 {{
    text-align: center;
    color: #38bdf8;
    font-size: 42px;
    font-weight: 700;
}}

.card {{
    background: rgba(30, 41, 59, 0.78);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    padding: 25px;
    border-radius: 18px;
    margin-top: 20px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.08);
}}

.stButton > button {{
    width: 100%;
    height: 50px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #38bdf8, #0ea5e9);
    color: white;
    font-size: 16px;
    font-weight: bold;
}}

.stButton > button:hover {{
    background: linear-gradient(90deg, #0ea5e9, #0284c7);
    color: white;
}}

[data-testid="stNumberInput"] {{
    background: rgba(255,255,255,0.04);
    padding: 8px;
    border-radius: 12px;
}}

label {{
    color: white !important;
    font-weight: 600;
}}

[data-testid="stMarkdownContainer"] p {{
    color: #e2e8f0;
    font-size: 18px;
}}
</style>
""", unsafe_allow_html=True)

# Cargar modelos
reg_model = joblib.load("models/reg_model.pkl")
clf_model = joblib.load("models/clf_model.pkl")

st.title("Predicción de Inmuebles")
st.write("Ingresa las características del inmueble para estimar el precio y el tipo.")

st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Área construida", min_value=10, max_value=1000, value=100)
    habitaciones = st.number_input("Habitaciones", min_value=1, max_value=10, value=3)

with col2:
    banios = st.number_input("Baños", min_value=1, max_value=10, value=2)

st.markdown('</div>', unsafe_allow_html=True)

if st.button("Predecir"):
    input_data = np.array([[area, habitaciones, banios]])

    precio = reg_model.predict(input_data)[0]
    tipo = clf_model.predict(input_data)[0]

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Resultados")
    st.write(f"💰 Precio estimado: {precio:.2f}")
    st.write(f"🏷 Tipo predicho: {tipo}")
    st.markdown('</div>', unsafe_allow_html=True)