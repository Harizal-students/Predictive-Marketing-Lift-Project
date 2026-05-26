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
    "premium subscriber berdasarkan contoh perilaku penggunaan layanan."
)

st.info(
    "Pengguna website cukup memilih salah satu contoh skenario user. "
    "Aplikasi akan menampilkan data contoh, probabilitas menjadi premium subscriber, "
    "segmentasi user, dan rekomendasi strategi marketing."
)

# =========================
# Scenario Data
# =========================
scenarios = {
    "Low Potential User - User pasif dan engagement rendah": {
        "age": 25,
        "male": 0,
        "friend_cnt": 10,
        "avg_friend_age": 25.0,
        "avg_friend_male": 0.5,
        "friend_country_cnt": 1,
        "subscriber_friend_cnt": 1,
        "songsListened": 1000,
        "lovedTracks": 50,
        "posts": 0,
        "playlists": 1,
        "shouts": 0,
        "tenure": 365,
        "good_country": 0
    },

    "Medium Potential User - User cukup aktif dan mulai terlibat": {
        "age": 28,
        "male": 0,
        "friend_cnt": 35,
        "avg_friend_age": 27.0,
        "avg_friend_male": 0.5,
        "friend_country_cnt": 2,
        "subscriber_friend_cnt": 6,
        "songsListened": 6000,
        "lovedTracks": 220,
        "posts": 5,
        "playlists": 6,
        "shouts": 8,
        "tenure": 650,
        "good_country": 1
    },

    "High Potential User - User sangat aktif dan layak diprioritaskan": {
        "age": 30,
        "male": 0,
        "friend_cnt": 80,
        "avg_friend_age": 30.0,
        "avg_friend_male": 0.5,
        "friend_country_cnt": 3,
        "subscriber_friend_cnt": 20,
        "songsListened": 15000,
        "lovedTracks": 600,
        "posts": 20,
        "playlists": 15,
        "shouts": 30,
        "tenure": 900,
        "good_country": 1
    }
}

# =========================
# Sidebar Scenario Selection
# =========================
st.sidebar.header("Pilih Contoh Skenario User")

selected_scenario = st.sidebar.selectbox(
    "Skenario User",
    list(scenarios.keys())
)

data = scenarios[selected_scenario]

st.sidebar.markdown("---")
st.sidebar.write("**Keterangan skenario:**")

if "Low Potential" in selected_scenario:
    st.sidebar.info(
        "User dengan aktivitas rendah, sedikit teman premium, dan interaksi sosial minim."
    )
elif "Medium Potential" in selected_scenario:
    st.sidebar.warning(
        "User cukup aktif, mulai banyak mendengarkan lagu, dan mulai menggunakan fitur sosial."
    )
else:
    st.sidebar.success(
        "User sangat aktif, memiliki banyak teman premium, dan engagement tinggi."
    )

# =========================
# Input Data for Model
# =========================
input_data = pd.DataFrame([{
    "age": data["age"],
    "male": data["male"],
    "friend_cnt": data["friend_cnt"],
    "avg_friend_age": data["avg_friend_age"],
    "avg_friend_male": data["avg_friend_male"],
    "friend_country_cnt": data["friend_country_cnt"],
    "subscriber_friend_cnt": data["subscriber_friend_cnt"],
    "songsListened": data["songsListened"],
    "lovedTracks": data["lovedTracks"],
    "posts": data["posts"],
    "playlists": data["playlists"],
    "shouts": data["shouts"],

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

    "tenure": data["tenure"],
    "good_country": data["good_country"],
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
# Display Scenario
# =========================
st.subheader("Skenario yang Dipilih")
st.write(f"**{selected_scenario}**")

summary_data = {
    "Age": data["age"],
    "Gender": "Male" if data["male"] == 1 else "Female",
    "Friend Count": data["friend_cnt"],
    "Average Friend Age": data["avg_friend_age"],
    "Average Friend Male": data["avg_friend_male"],
    "Friend Country Count": data["friend_country_cnt"],
    "Subscriber Friend Count": data["subscriber_friend_cnt"],
    "Songs Listened": data["songsListened"],
    "Loved Tracks": data["lovedTracks"],
    "Posts": data["posts"],
    "Playlists": data["playlists"],
    "Shouts": data["shouts"],
    "Tenure": data["tenure"],
    "Good Country": "Yes" if data["good_country"] == 1 else "No"
}

st.subheader("Data Contoh User")
st.table(pd.DataFrame(summary_data.items(), columns=["Variable", "Value"]))

with st.expander("Lihat Data Input untuk Model"):
    st.dataframe(input_data)

# =========================
# Prediction
# =========================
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
# Interpretation
# =========================
st.subheader("Interpretasi Hasil")

if segment == "High Potential":
    st.success(
        "User ini memiliki potensi tinggi untuk dikonversi menjadi premium subscriber. "
        "Perilaku user menunjukkan engagement yang kuat terhadap layanan, seperti intensitas "
        "mendengarkan lagu tinggi, banyak loved tracks, banyak playlist, serta memiliki teman premium."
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
        "User ini cukup potensial, tetapi masih perlu didorong agar lebih siap melakukan upgrade. "
        "User sudah menunjukkan aktivitas penggunaan, tetapi engagement belum sekuat kategori High Potential."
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
        "User ini masih berada pada kategori potensi rendah. Fokus utama bukan langsung menjual premium, "
        "tetapi meningkatkan engagement terlebih dahulu."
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
# Scenario Comparison
# =========================
st.divider()
st.subheader("Perbandingan Contoh Skenario")

comparison_rows = []

for scenario_name, scenario_data in scenarios.items():
    temp_input = pd.DataFrame([{
        "age": scenario_data["age"],
        "male": scenario_data["male"],
        "friend_cnt": scenario_data["friend_cnt"],
        "avg_friend_age": scenario_data["avg_friend_age"],
        "avg_friend_male": scenario_data["avg_friend_male"],
        "friend_country_cnt": scenario_data["friend_country_cnt"],
        "subscriber_friend_cnt": scenario_data["subscriber_friend_cnt"],
        "songsListened": scenario_data["songsListened"],
        "lovedTracks": scenario_data["lovedTracks"],
        "posts": scenario_data["posts"],
        "playlists": scenario_data["playlists"],
        "shouts": scenario_data["shouts"],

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

        "tenure": scenario_data["tenure"],
        "good_country": scenario_data["good_country"],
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

    temp_probability = model.predict_proba(temp_input)[0][1]

    if temp_probability >= 0.70:
        temp_segment = "High Potential"
    elif temp_probability >= 0.40:
        temp_segment = "Medium Potential"
    else:
        temp_segment = "Low Potential"

    comparison_rows.append({
        "Skenario": scenario_name,
        "Songs Listened": scenario_data["songsListened"],
        "Loved Tracks": scenario_data["lovedTracks"],
        "Playlists": scenario_data["playlists"],
        "Subscriber Friend Count": scenario_data["subscriber_friend_cnt"],
        "Probability": f"{temp_probability:.2%}",
        "Segment": temp_segment
    })

comparison_df = pd.DataFrame(comparison_rows)
st.dataframe(comparison_df, use_container_width=True)

# =========================
# Footer
# =========================
st.divider()

st.caption(
    "High Note Premium Subscriber Predictor | Digital Marketing Predictive Model "
    "| Built with Python, scikit-learn, and Streamlit"
)