import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# === PAGE CONFIG ===
st.set_page_config(
    page_title="Analisis Sentimen Film",
    page_icon="🎬",
    layout="wide"
)

# === LOAD MODEL & DATA ===
@st.cache_resource
def load_model():
    with open('model_sentimen.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return model, tfidf

@st.cache_data
def load_data():
    df = pd.read_csv('movies_labeled.csv')
    return df

model, tfidf = load_model()
df = load_data()

# === HEADER ===
st.title("🎬 Analisis Sentimen Film Letterboxd")
st.markdown("Aplikasi analisis sentimen berdasarkan rating film dari dataset Letterboxd")
st.divider()

# === SIDEBAR ===
st.sidebar.title("🎛️ Menu")
menu = st.sidebar.radio("Pilih Halaman", [
    "🏠 Dashboard",
    "🔍 Prediksi Sentimen",
    "📊 Eksplorasi Data",
    "📁 Analisis Batch (CSV)"
])

# =====================
# HALAMAN 1: DASHBOARD
# =====================
if menu == "🏠 Dashboard":
    st.header("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Film", f"{len(df):,}")
    with col2:
        st.metric("Film Positif", f"{len(df[df['sentiment']=='positif']):,}")
    with col3:
        st.metric("Film Netral", f"{len(df[df['sentiment']=='netral']):,}")
    with col4:
        st.metric("Film Negatif", f"{len(df[df['sentiment']=='negatif']):,}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribusi Sentimen")
        sentiment_counts = df['sentiment'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {'positif': '#2ecc71', 'netral': '#95a5a6', 'negatif': '#e74c3c'}
        bars = ax.bar(sentiment_counts.index,
                      sentiment_counts.values,
                      color=[colors[s] for s in sentiment_counts.index],
                      edgecolor='black')
        for bar, val in zip(bars, sentiment_counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    f'{val:,}', ha='center', fontsize=10)
        ax.set_xlabel("Sentimen")
        ax.set_ylabel("Jumlah Film")
        ax.set_title("Distribusi Label Sentimen")
        st.pyplot(fig)

    with col2:
        st.subheader("Distribusi Rating")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        df['rating'].hist(bins=20, ax=ax2, color='steelblue', edgecolor='black')
        ax2.set_xlabel("Rating")
        ax2.set_ylabel("Jumlah Film")
        ax2.set_title("Distribusi Rating Film")
        st.pyplot(fig2)

    st.subheader("🎬 Sample Film per Sentimen")
    for sent, color in [('positif', '🟢'), ('netral', '⚪'), ('negatif', '🔴')]:
        with st.expander(f"{color} Film {sent.capitalize()} (5 contoh)"):
            sample = df[df['sentiment'] == sent][['name', 'rating', 'description']].head(5)
            st.dataframe(sample, use_container_width=True)

# =====================
# HALAMAN 2: PREDIKSI
# =====================
elif menu == "🔍 Prediksi Sentimen":
    st.header("🔍 Prediksi Sentimen Film")
    st.markdown("Masukkan deskripsi film untuk diprediksi sentimennya")

    # Input manual
    user_input = st.text_area(
        "📝 Deskripsi Film",
        placeholder="Contoh: A thrilling adventure about survival in space...",
        height=150
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        predict_btn = st.button("🔮 Prediksi", type="primary", use_container_width=True)

    if predict_btn and user_input.strip():
        input_tfidf = tfidf.transform([user_input])
        prediction = model.predict(input_tfidf)[0]

        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_tfidf)[0]
            classes = model.classes_
        else:
            proba = None

        st.divider()
        if prediction == 'positif':
            st.success(f"### 🟢 Sentimen: POSITIF")
        elif prediction == 'netral':
            st.warning(f"### ⚪ Sentimen: NETRAL")
        else:
            st.error(f"### 🔴 Sentimen: NEGATIF")

        if proba is not None:
            st.subheader("Probabilitas Prediksi")
            prob_df = pd.DataFrame({'Sentimen': classes, 'Probabilitas': proba})
            prob_df = prob_df.sort_values('Probabilitas', ascending=False)

            fig, ax = plt.subplots(figsize=(6, 3))
            colors_map = {'positif': '#2ecc71', 'netral': '#95a5a6', 'negatif': '#e74c3c'}
            ax.barh(prob_df['Sentimen'], prob_df['Probabilitas'],
                    color=[colors_map[s] for s in prob_df['Sentimen']])
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probabilitas")
            ax.set_title("Distribusi Probabilitas")
            for i, (val, label) in enumerate(zip(prob_df['Probabilitas'], prob_df['Sentimen'])):
                ax.text(val + 0.01, i, f'{val:.2%}', va='center')
            st.pyplot(fig)

    elif predict_btn:
        st.warning("⚠️ Masukkan deskripsi film terlebih dahulu!")

    # Cari film dari dataset
    st.divider()
    st.subheader("🔎 Cari Film di Dataset")
    search_query = st.text_input("Nama film", placeholder="Contoh: Barbie")
    if search_query:
        results = df[df['name'].str.contains(search_query, case=False, na=False)][['name', 'rating', 'sentiment', 'description']].head(10)
        if len(results) > 0:
            st.dataframe(results, use_container_width=True)
        else:
            st.info("Film tidak ditemukan.")

# =====================
# HALAMAN 3: EKSPLORASI
# =====================
elif menu == "📊 Eksplorasi Data":
    st.header("📊 Eksplorasi Data")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Rating per Sentimen")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {'positif': '#2ecc71', 'netral': '#95a5a6', 'negatif': '#e74c3c'}
        for sent in ['positif', 'netral', 'negatif']:
            subset = df[df['sentiment'] == sent]['rating'].dropna()
            ax.hist(subset, bins=15, alpha=0.6, label=sent, color=colors[sent])
        ax.set_xlabel("Rating")
        ax.set_ylabel("Jumlah Film")
        ax.set_title("Distribusi Rating per Sentimen")
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.subheader("Boxplot Rating per Sentimen")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        data_box = [df[df['sentiment'] == s]['rating'].dropna() for s in ['negatif', 'netral', 'positif']]
        bp = ax2.boxplot(data_box, labels=['negatif', 'netral', 'positif'], patch_artist=True)
        for patch, color in zip(bp['boxes'], ['#e74c3c', '#95a5a6', '#2ecc71']):
            patch.set_facecolor(color)
        ax2.set_ylabel("Rating")
        ax2.set_title("Boxplot Rating per Sentimen")
        st.pyplot(fig2)

    # Statistik per sentimen
    st.subheader("📈 Statistik Rating per Sentimen")
    stats = df.groupby('sentiment')['rating'].describe().round(3)
    st.dataframe(stats, use_container_width=True)

    # Top film
    st.subheader("🏆 Top 10 Film Rating Tertinggi")
    top_films = df.nlargest(10, 'rating')[['name', 'rating', 'sentiment']].reset_index(drop=True)
    st.dataframe(top_films, use_container_width=True)

# =====================
# HALAMAN 4: BATCH
# =====================
elif menu == "📁 Analisis Batch (CSV)":
    st.header("📁 Analisis Batch dari CSV")
    st.markdown("Upload file CSV dengan kolom `description` untuk diprediksi sentimennya")

    uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded_file:
        df_upload = pd.read_csv(uploaded_file)
        st.subheader("Preview Data")
        st.dataframe(df_upload.head(), use_container_width=True)

        if 'description' not in df_upload.columns:
            st.error("❌ CSV harus memiliki kolom 'description'!")
        else:
            if st.button("🔮 Analisis Semua", type="primary"):
                with st.spinner("Menganalisis..."):
                    df_upload = df_upload.dropna(subset=['description'])
                    X = tfidf.transform(df_upload['description'])
                    df_upload['sentiment_prediksi'] = model.predict(X)

                st.success("✅ Analisis selesai!")
                st.dataframe(df_upload, use_container_width=True)

                # Distribusi hasil
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Distribusi Sentimen")
                    fig, ax = plt.subplots()
                    df_upload['sentiment_prediksi'].value_counts().plot(
                        kind='pie', autopct='%1.1f%%',
                        colors=['#2ecc71', '#95a5a6', '#e74c3c'], ax=ax)
                    st.pyplot(fig)

                # Download hasil
                csv_result = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Hasil",
                    csv_result,
                    "hasil_sentimen.csv",
                    "text/csv"
                )

# === FOOTER ===
st.divider()
st.markdown("<center>🎬 Letterboxd Sentiment Analysis App | Dataset: Letterboxd (GPL-3.0)</center>", unsafe_allow_html=True)
