import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Kendali Pompa Irigasi", page_icon="💧", layout="wide")

FITUR = ['Temperature_C', 'Humidity_pct', 'Soil_Moisture_pct', 'Light_Intensity']

@st.cache_resource
def muat_model():
    return joblib.load('model_pompa.pkl')

@st.cache_data
def muat_data():
    return pd.read_csv('dataset.csv', sep=None, engine='python')

model = muat_model()
df = muat_data()

st.title("💧 Kendali Pompa Irigasi Otomatis")
st.caption("Prediksi status pompa (ON/OFF) menggunakan Random Forest")

# nilai awal slider = nilai tengah dataset
for f in FITUR:
    if f not in st.session_state:
        st.session_state[f] = float(df[f].median())

# tombol data acak dari dataset
if st.button("🎲 Ambil data acak dari dataset"):
    baris = df.sample(1).iloc[0]
    for f in FITUR:
        st.session_state[f] = float(baris[f])

kiri, kanan = st.columns(2)

with kiri:
    st.subheader("Input Sensor")
    nilai = [st.slider(f, float(df[f].min()), float(df[f].max()), key=f) for f in FITUR]

with kanan:
    st.subheader("Hasil Prediksi")
    data = pd.DataFrame([nilai], columns=FITUR)
    hasil = model.predict(data)[0]
    yakin = model.predict_proba(data)[0].max() * 100
    if hasil == 1:
        st.success("🟢 POMPA ON")
    else:
        st.error("🔴 POMPA OFF")
    st.write(f"Keyakinan model: {yakin:.1f}%")

st.subheader("Sensor yang paling berpengaruh")
st.bar_chart(pd.Series(model.feature_importances_, index=FITUR).sort_values())