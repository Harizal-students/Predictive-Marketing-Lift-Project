import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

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
# Helper Functions
# =========================
def build_input_data(data):
    return pd.DataFrame([{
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


def get_segment(probability):
    if probability >= 0.70:
        return "High Potential"
    elif probability >= 0.40:
        return "Medium Potential"
    else:
        return "Low Potential"


def get_segment_color(segment):
    if segment == "High Potential":
        return "#22c55e"
    elif segment == "Medium Potential":
        return "#f59e0b"
    else:
        return "#38bdf8"


def make_summary_data(data):
    return {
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


# =========================
# Header
# =========================
st.title("High Note Premium Subscriber Predictor")
st.write(
    "Aplikasi ini memprediksi potensi seorang free subscriber untuk menjadi "
    "premium subscriber berdasarkan perilaku penggunaan layanan."
)

st.info(
    "Aplikasi mendukung dua mode: memilih contoh skenario user atau mengisi data manual. "
    "Hasil prediksi ditampilkan dalam bentuk probabilitas, segmentasi, grafik dinamis, "
    "dan rekomendasi strategi marketing."
)

# =========================
# Sidebar Input Mode
# =========================
st.sidebar.header("Pengaturan Input")

input_mode = st.sidebar.radio(
    "Pilih Mode Input",
    [
        "Pilih Contoh Skenario User",
        "Input Manual User"
    ]
)

if input_mode == "Pilih Contoh Skenario User":
    st.sidebar.subheader("Pilih Skenario")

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

else:
    st.sidebar.subheader("Input Manual Data User")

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

    data = {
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
        "tenure": tenure,
        "good_country": good_country
    }

# =========================
# Prediction
# =========================
input_data = build_input_data(data)
probability = model.predict_proba(input_data)[0][1]
segment = get_segment(probability)
segment_color = get_segment_color(segment)

# =========================
# Main Layout
# =========================
if input_mode == "Pilih Contoh Skenario User":
    st.subheader("Skenario yang Dipilih")
    st.write(f"**{selected_scenario}**")
else:
    st.subheader("Mode Input Manual")
    st.write("Data berikut berasal dari input manual pengguna website.")

summary_data = make_summary_data(data)

st.subheader("Data User")
st.table(pd.DataFrame(summary_data.items(), columns=["Variable", "Value"]))

with st.expander("Lihat Data Input untuk Model"):
    st.dataframe(input_data, use_container_width=True)

# =========================
# Prediction Result
# =========================
st.subheader("Hasil Prediksi")

col1, col2, col3 = st.columns(3)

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

with col3:
    st.metric(
        "Marketing Priority Score",
        f"{round(probability * 100, 2)} / 100"
    )

st.progress(float(probability))

# =========================
# Dynamic Predictive Gauge
# =========================
st.subheader("Grafik Dinamis Prediksi Premium Subscriber")

gauge_fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=probability * 100,
    number={"suffix": "%"},
    title={"text": "Premium Conversion Probability"},
    gauge={
        "axis": {"range": [0, 100]},
        "bar": {"color": segment_color},
        "steps": [
            {"range": [0, 40], "color": "rgba(56, 189, 248, 0.25)"},
            {"range": [40, 70], "color": "rgba(245, 158, 11, 0.25)"},
            {"range": [70, 100], "color": "rgba(34, 197, 94, 0.25)"}
        ],
        "threshold": {
            "line": {"color": "white", "width": 4},
            "thickness": 0.75,
            "value": probability * 100
        }
    }
))

gauge_fig.update_layout(
    height=350,
    margin=dict(l=30, r=30, t=60, b=20)
)

st.plotly_chart(gauge_fig, use_container_width=True)

# =========================
# User Behavior Chart
# =========================
st.subheader("Grafik Perilaku User")

behavior_df = pd.DataFrame({
    "Indicator": [
        "Friend Count",
        "Subscriber Friend Count",
        "Songs Listened",
        "Loved Tracks",
        "Posts",
        "Playlists",
        "Shouts",
        "Tenure"
    ],
    "Value": [
        data["friend_cnt"],
        data["subscriber_friend_cnt"],
        data["songsListened"],
        data["lovedTracks"],
        data["posts"],
        data["playlists"],
        data["shouts"],
        data["tenure"]
    ]
})

behavior_fig = px.bar(
    behavior_df,
    x="Indicator",
    y="Value",
    text="Value",
    title="User Engagement Indicators"
)

behavior_fig.update_traces(textposition="outside")
behavior_fig.update_layout(
    height=420,
    xaxis_title="Indikator",
    yaxis_title="Nilai",
    margin=dict(l=30, r=30, t=60, b=30)
)

st.plotly_chart(behavior_fig, use_container_width=True)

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
    temp_input = build_input_data(scenario_data)
    temp_probability = model.predict_proba(temp_input)[0][1]
    temp_segment = get_segment(temp_probability)

    comparison_rows.append({
        "Skenario": scenario_name,
        "Songs Listened": scenario_data["songsListened"],
        "Loved Tracks": scenario_data["lovedTracks"],
        "Playlists": scenario_data["playlists"],
        "Subscriber Friend Count": scenario_data["subscriber_friend_cnt"],
        "Probability": temp_probability,
        "Segment": temp_segment
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_df_display = comparison_df.copy()
comparison_df_display["Probability"] = comparison_df_display["Probability"].apply(lambda x: f"{x:.2%}")

st.dataframe(comparison_df_display, use_container_width=True)

comparison_fig = px.bar(
    comparison_df,
    x="Skenario",
    y="Probability",
    color="Segment",
    text=comparison_df["Probability"].apply(lambda x: f"{x:.2%}"),
    title="Perbandingan Probability antar Skenario"
)

comparison_fig.update_traces(textposition="outside")
comparison_fig.update_layout(
    height=450,
    xaxis_title="Skenario",
    yaxis_title="Probability",
    yaxis_tickformat=".0%",
    margin=dict(l=30, r=30, t=60, b=120)
)

st.plotly_chart(comparison_fig, use_container_width=True)

# =========================
# Lift Project Illustration
# =========================
st.divider()
st.subheader("Ilustrasi Lift Project untuk Prioritas Campaign")

lift_df = pd.DataFrame({
    "Target Group": [
        "Random Targeting",
        "Model-Based Targeting",
        "High Potential Segment"
    ],
    "Estimated Conversion Power": [
        1.0,
        2.13,
        4.17
    ]
})

lift_fig = px.bar(
    lift_df,
    x="Target Group",
    y="Estimated Conversion Power",
    text="Estimated Conversion Power",
    title="Ilustrasi Lift: Targeting Berbasis Model vs Random Targeting"
)

lift_fig.update_traces(textposition="outside")
lift_fig.update_layout(
    height=420,
    xaxis_title="Strategi Targeting",
    yaxis_title="Lift",
    margin=dict(l=30, r=30, t=60, b=40)
)

st.plotly_chart(lift_fig, use_container_width=True)

st.caption(
    "Ilustrasi lift menunjukkan bahwa targeting berbasis model dapat membantu memprioritaskan "
    "user yang lebih berpeluang menjadi premium subscriber dibanding pendekatan acak."
)

# =========================
# Footer
# =========================
st.divider()

st.caption(
    "High Note Premium Subscriber Predictor | Digital Marketing Predictive Model "
    "| Built with Python, scikit-learn, Streamlit, and Plotly"
)