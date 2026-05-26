import streamlit as st
import pandas as pd
import joblib
import numpy as np

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="High Note Premium Subscriber Predictor",
    layout="wide"
)

# =========================
# Load Model
# =========================
@st.cache_resource
def load_model():
    model = joblib.load("premium_model.pkl")

    # Fix compatibility issue antara model dari Colab dan scikit-learn lokal
    try:
        imputer = model.named_steps.get("imputer")
        if imputer is not None and not hasattr(imputer, "_fill_dtype"):
            imputer._fill_dtype = np.dtype("float64")
    except Exception as e:
        st.warning(f"Compatibility warning: {e}")

    return model


model = load_model()

# =========================
# Header
# =========================
st.title("High Note Premium Subscriber Predictor")

st.write(
    "Aplikasi ini memprediksi potensi seorang free subscriber untuk menjadi "
    "premium subscriber berdasarkan perilaku penggunaan layanan."
)

st.info(
    "Model ini digunakan sebagai alat bantu digital marketing untuk memberikan "
    "lead scoring, segmentasi user, dan rekomendasi strategi konversi dari free "
    "subscriber menjadi premium subscriber."
)

# =========================
# Sidebar Input
# =========================
st.sidebar.header("Input Data User")

age = st.sidebar.number_input("Age", min_value=8, max_value=100, value=25)

male = st.sidebar.selectbox(
    "Gender",
    [0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)

friend_cnt = st.sidebar.number_input("Friend Count", min_value=0, value=10)
avg_friend_age = st.sidebar.number_input("Average Friend Age", min_value=0.0, value=25.0)
avg_friend_male = st.sidebar.number_input(
    "Average Friend Male",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)
friend_country_cnt = st.sidebar.number_input("Friend Country Count", min_value=0, value=1)
subscriber_friend_cnt = st.sidebar.number_input("Subscriber Friend Count", min_value=0, value=1)

songsListened = st.sidebar.number_input("Songs Listened", min_value=0, value=1000)
lovedTracks = st.sidebar.number_input("Loved Tracks", min_value=0, value=50)
posts = st.sidebar.number_input("Posts", min_value=0, value=0)
playlists = st.sidebar.number_input("Playlists", min_value=0, value=1)
shouts = st.sidebar.number_input("Shouts", min_value=0, value=0)

tenure = st.sidebar.number_input("Tenure", min_value=0, value=365)

good_country = st.sidebar.selectbox(
    "Good Country",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

# =========================
# Input Data for Model
# =========================
input_data = pd.DataFrame([{
    "age": age,
    "male": male,
    "friend_cnt": friend_cnt,
    "avg_friend_age": avg_friend_age,
    "avg_friend_male": avg_friend_male,
    "friend_country_cnt": friend_country_cnt,
    "subscriber_friend_cnt": subscriber_friend_cnt,
    "songsListened": songsListened,
    "lovedTracks": lovedTracks,
    "posts": posts,
    "playlists": playlists,
    "shouts": shouts,

    "delta1_friend_cnt": 0,
    "delta1_avg_friend_age": 0,
    "delta1_avg_friend_male": 0,
    "delta1_friend_country_cnt": 0,
    "delta1_subscriber_friend_cnt": 0,
    "delta1_songsListened": 0,
    "delta1_lovedTracks": 0,
    "delta1_posts": 0,
    "delta1_playlists": 0,
    "delta1_shouts": 0,

    "tenure": tenure,
    "good_country": good_country,
    "delta1_good_country": 0,

    "delta2_friend_cnt": 0,
    "delta2_avg_friend_age": 0,
    "delta2_avg_friend_male": 0,
    "delta2_friend_country_cnt": 0,
    "delta2_subscriber_friend_cnt": 0,
    "delta2_songsListened": 0,
    "delta2_lovedTracks": 0,
    "delta2_posts": 0,
    "delta2_playlists": 0,
    "delta2_good_country": 0
}])

# =========================
# Display Input Summary
# =========================
st.subheader("Ringkasan Data Input User")

summary_data = {
    "Age": age,
    "Gender": "Male" if male == 1 else "Female",
    "Friend Count": friend_cnt,
    "Average Friend Age": avg_friend_age,
    "Average Friend Male": avg_friend_male,
    "Friend Country Count": friend_country_cnt,
    "Subscriber Friend Count": subscriber_friend_cnt,
    "Songs Listened": songsListened,
    "Loved Tracks": lovedTracks,
    "Posts": posts,
    "Playlists": playlists,
    "Shouts": shouts,
    "Tenure": tenure,
    "Good Country": "Yes" if good_country == 1 else "No"
}

st.table(pd.DataFrame(summary_data.items(), columns=["Variable", "Value"]))

with st.expander("Lihat Data Input untuk Model"):
    st.dataframe(input_data)

# =========================
# Prediction
# =========================
if st.button("Prediksi Potensi Premium"):
    probability = model.predict_proba(input_data)[0][1]

    if probability >= 0.70:
        segment = "High Potential"
    elif probability >= 0.40:
        segment = "Medium Potential"
    else:
        segment = "Low Potential"

    st.subheader("Hasil Prediksi")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Probability Menjadi Premium Subscriber",
            f"{probability:.2%}"
        )

    with col2:
        st.metric(
            "Segmentasi User",
            segment
        )

    # =========================
    # Business Interpretation
    # =========================
    st.subheader("Interpretasi Hasil")

    if segment == "High Potential":
        st.success(
            "User ini memiliki potensi tinggi untuk dikonversi menjadi premium subscriber. "
            "Perilaku user menunjukkan tingkat engagement yang kuat terhadap layanan."
        )

        st.subheader("Rekomendasi Strategi Marketing")
        st.write(
            "- Berikan premium trial 7–14 hari.\n"
            "- Tawarkan diskon terbatas untuk upgrade premium.\n"
            "- Gunakan pesan personal seperti menikmati musik tanpa iklan.\n"
            "- Tawarkan referral premium atau ajakan dari teman yang sudah premium.\n"
            "- Prioritaskan user ini dalam campaign berbayar atau retargeting."
        )

    elif segment == "Medium Potential":
        st.warning(
            "User ini cukup potensial, tetapi masih perlu didorong agar lebih siap "
            "melakukan upgrade ke premium subscriber."
        )

        st.subheader("Rekomendasi Strategi Marketing")
        st.write(
            "- Edukasi user tentang manfaat fitur premium.\n"
            "- Tampilkan perbandingan free dan premium account.\n"
            "- Gunakan retargeting campaign melalui email, push notification, atau in-app message.\n"
            "- Dorong user untuk membuat playlist, menyukai lagu, dan menggunakan fitur sosial.\n"
            "- Berikan promo ringan, bukan diskon besar."
        )

    else:
        st.info(
            "User ini masih berada pada kategori potensi rendah. Fokus utama bukan langsung "
            "menjual premium, tetapi meningkatkan engagement terlebih dahulu."
        )

        st.subheader("Rekomendasi Strategi Marketing")
        st.write(
            "- Jangan langsung menggunakan hard selling premium.\n"
            "- Berikan rekomendasi lagu yang lebih personal.\n"
            "- Dorong user untuk membuat playlist dan menyukai lagu.\n"
            "- Ajak user menambah teman atau menggunakan fitur sosial.\n"
            "- Setelah aktivitas meningkat, user dapat masuk ke campaign premium."
        )

# =========================
# Footer
# =========================
st.divider()

st.caption(
    "High Note Premium Subscriber Predictor | Digital Marketing Predictive Model "
    "| Built with Python, scikit-learn, and Streamlit"
)