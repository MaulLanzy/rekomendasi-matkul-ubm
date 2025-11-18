import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KEYWORD_MAPPING = {
    "menggambar": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "gambar": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "seni": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "jualan": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "dagang": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "bisnis": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "ngoding": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "coding": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "komputer": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "hitung": "akuntansi statistika matematika ekonomi keuangan pajak finance analisis",
    "angka": "akuntansi statistika matematika ekonomi keuangan pajak finance analisis",
    "uang": "akuntansi statistika matematika ekonomi keuangan pajak finance analisis",
    "jalan-jalan": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "traveling": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "pariwisata": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "masak": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "memasak": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "kuliner": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "desain": "desain visual kreatif grafis komunikasi media digital",
    "komunikasi": "komunikasi media jurnalistik broadcast public relations PR",
    "film": "film broadcasting multimedia produksi sinema animasi video",
    "musik": "musik audio sound production recording entertainment",
    "olahraga": "sport fitness kesehatan health wellness management",
    "data": "data science analytics statistika machine learning artificial intelligence AI",
}

@st.cache_data
def load_data():
    """Load dan prepare data mata kuliah dari CSV"""
    df = pd.read_csv('List Mata Kuliah UBM.xlsx - Sheet1.csv')
    
    df = df.dropna()
    
    df['combined_features'] = df['Course'].astype(str) + ' ' + df['Program'].astype(str)
    
    return df

def expand_query(user_query):
    """Expand user query dengan keyword mapping untuk smart search"""
    expanded_query = user_query.lower()
    
    for keyword, expansion in KEYWORD_MAPPING.items():
        if keyword in expanded_query:
            expanded_query += ' ' + expansion
    
    return expanded_query

def get_recommendations(user_query, df_filtered, top_n=10):
    """Generate rekomendasi mata kuliah menggunakan TF-IDF dan Cosine Similarity"""
    if not user_query.strip():
        return pd.DataFrame()
    
    if df_filtered.empty:
        return pd.DataFrame()
    
    expanded_query = expand_query(user_query)
    
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    
    tfidf_matrix = tfidf_vectorizer.fit_transform(df_filtered['combined_features'])
    
    query_vec = tfidf_vectorizer.transform([expanded_query])
    
    cosine_similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    df_results = df_filtered.copy()
    df_results['Similarity Score'] = cosine_similarities
    
    df_results = df_results[df_results['Similarity Score'] > 0]
    
    df_results = df_results.sort_values('Similarity Score', ascending=False).head(top_n)
    
    df_results['Similarity Score'] = (df_results['Similarity Score'] * 100).round(2)
    
    return df_results[['Program', 'Semester', 'Course', 'Similarity Score']]

def main():
    st.set_page_config(
        page_title="Rekomendasi Mata Kuliah UBM",
        page_icon="🎓",
        layout="wide"
    )
    
    st.title("🎓 Sistem Rekomendasi Mata Kuliah UBM (MVP)")
    st.markdown("---")
    
    df = load_data()
    
    st.sidebar.header("🔍 Filter Pencarian")
    st.sidebar.markdown("Pilih jurusan dan semester untuk mempersempit hasil rekomendasi")
    
    program_list = ["Semua Jurusan"] + sorted(df['Program'].unique().tolist())
    selected_program = st.sidebar.selectbox(
        "📚 Pilih Jurusan:",
        options=program_list,
        help="Pilih jurusan yang ingin Anda lihat mata kuliahnya"
    )
    
    semester_list = ["Semua Semester"] + sorted(df['Semester'].unique().tolist())
    selected_semester = st.sidebar.selectbox(
        "📅 Pilih Semester:",
        options=semester_list,
        help="Pilih semester yang ingin Anda lihat mata kuliahnya"
    )
    
    st.sidebar.markdown("---")
    
    df_filtered = df.copy()
    
    if selected_program != "Semua Jurusan":
        df_filtered = df_filtered[df_filtered['Program'] == selected_program]
    
    if selected_semester != "Semua Semester":
        df_filtered = df_filtered[df_filtered['Semester'] == selected_semester]
    
    st.sidebar.info(f"📊 **Total mata kuliah tersedia:** {len(df_filtered)}")
    
    if df_filtered.empty:
        st.error("⚠️ Data tidak ditemukan untuk kombinasi jurusan dan semester yang dipilih. Silakan ubah filter Anda.")
        return
    
    st.markdown("""
    ### 💡 Cara Menggunakan:
    1. **Pilih Filter** di sidebar (jurusan & semester) - opsional
    2. **Ketik minat atau hobi** kamu dengan bahasa santai
    3. Sistem akan mencari mata kuliah yang **cocok** dengan minat kamu
    4. Semakin tinggi skor, semakin cocok mata kuliah tersebut!
    
    **Contoh:** "Saya suka menggambar dan jalan-jalan" atau "Saya tertarik ngoding dan data"
    """)
    
    user_input = st.text_area(
        "✍️ Masukkan minat atau hobi kamu:",
        placeholder="Contoh: Saya suka menggambar dan jalan-jalan, saya tertarik dengan seni dan desain visual...",
        help="Gunakan bahasa santai, sistem akan memahami kata-kata seperti 'ngoding', 'jualan', 'masak', dll.",
        height=100
    )
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        search_button = st.button("🔍 Cari Rekomendasi", type="primary", use_container_width=True)
    
    if search_button and user_input:
        with st.spinner("🔄 Mencari mata kuliah yang cocok untuk kamu..."):
            recommendations = get_recommendations(user_input, df_filtered, top_n=10)
            
            if not recommendations.empty:
                st.success(f"✅ Ditemukan **{len(recommendations)} mata kuliah** yang cocok dengan minat kamu!")
                
                st.markdown("### 📚 Rekomendasi Mata Kuliah:")
                
                st.dataframe(
                    recommendations,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Program": st.column_config.TextColumn("Program Studi", width="medium"),
                        "Semester": st.column_config.NumberColumn("Semester", width="small"),
                        "Course": st.column_config.TextColumn("Nama Mata Kuliah", width="large"),
                        "Similarity Score": st.column_config.ProgressColumn(
                            "Skor Kesesuaian (%)",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                            width="medium"
                        )
                    }
                )
                
                st.markdown("---")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Total Rekomendasi", len(recommendations))
                with col_b:
                    avg_score = recommendations['Similarity Score'].mean()
                    st.metric("Rata-rata Skor", f"{avg_score:.2f}%")
                
                st.info(f"💡 **Tips:** Skor menunjukkan tingkat kesesuaian mata kuliah dengan minat kamu. Semakin tinggi skor (mendekati 100%), semakin cocok!")
                
            else:
                st.warning("❌ Tidak ditemukan mata kuliah yang cocok dengan kata kunci Anda. Coba gunakan kata kunci yang berbeda atau ubah filter!")
    
    elif search_button and not user_input:
        st.warning("⚠️ Silakan masukkan minat atau hobi kamu terlebih dahulu!")
    
    st.markdown("---")
    
    col_exp1, col_exp2 = st.columns(2)
    
    with col_exp1:
        with st.expander("📖 Kata Kunci yang Dipahami Sistem"):
            st.markdown("""
            Sistem memahami berbagai kata santai seperti:
            - **Kreatif/Seni:** menggambar, gambar, seni, desain
            - **Bisnis:** jualan, dagang, bisnis
            - **Teknologi:** ngoding, coding, komputer
            - **Keuangan:** hitung, angka, uang
            - **Pariwisata:** jalan-jalan, traveling, pariwisata
            - **Kuliner:** masak, memasak, kuliner
            - **Media:** komunikasi, film, musik
            - **Data:** data, analytics, machine learning
            - **Olahraga:** olahraga, sport, fitness
            """)
    
    with col_exp2:
        with st.expander("ℹ️ Tentang Sistem"):
            st.markdown(f"""
            **Sistem Rekomendasi Mata Kuliah UBM**
            
            - 📊 Total Database: **{len(df)} mata kuliah**
            - 🎯 Algoritma: **TF-IDF + Cosine Similarity**
            - 🧠 Smart Search: **Keyword Expansion**
            - 🎓 Program Studi: **{len(df['Program'].unique())} jurusan**
            - 📅 Semester: **1 - 8**
            
            Sistem ini menggunakan AI untuk menemukan mata kuliah yang paling sesuai dengan minat dan hobi Anda!
            """)

if __name__ == "__main__":
    main()
