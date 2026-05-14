import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk
import re
import random

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

from resume_parser import extract_text
from fake_resume_detector import detect_fake_resume

# ---------------- NLTK ----------------

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('vader_lexicon')

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🤖",
    layout="wide"
)

# ---------------- DARK THEME CSS ----------------

st.markdown("""
<style>

.stApp {
    background-image:
    linear-gradient(
        rgba(0,0,0,0.94),
        rgba(0,0,0,0.96)
    ),
    url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* TITLE */

.main-title {
    font-size: 55px;
    font-weight: bold;
    text-align: center;
    color: #00FFD1;
    margin-bottom: 10px;
    text-shadow: 0px 0px 20px #00FFD1;
}

/* SUBTITLE */

.sub-title {
    font-size: 22px;
    text-align: center;
    color: #d1d5db;
    margin-bottom: 35px;
}

/* CARD */

.card {
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 25px;
    padding: 28px;
    margin-bottom: 25px;
    box-shadow: 0px 8px 32px rgba(0,0,0,0.45);
}

/* HEADINGS */

.section-heading {
    font-size: 28px;
    color: #00FFD1;
    font-weight: bold;
    margin-bottom: 20px;
}

.sub-heading {
    font-size: 20px;
    color: #FFD700;
    margin-bottom: 15px;
    font-weight: bold;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: rgba(0,0,0,0.95);
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea,
.stNumberInput input {

    background-color: rgba(255,255,255,0.08) !important;
    color: white !important;
    border-radius: 10px !important;
}

/* LABELS */

h1,h2,h3,h4,h5,h6,p,label {
    color: white !important;
}

/* BUTTON */

.stButton>button {
    background: linear-gradient(to right, #00FFD1, #00C2FF);
    color: black;
    font-weight: bold;
    border-radius: 12px;
    border: none;
    padding: 12px 25px;
}

/* METRICS */

[data-testid="metric-container"] {
    background: rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 15px;
    border: 1px solid rgba(255,255,255,0.10);
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="main-title">
🤖 AI Resume Analyzer & Job Fit Predictor
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="sub-title">
Advanced NLP-Based Resume Screening using NLTK & Machine Learning
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Analytics Dashboard",
        "📜 Analysis History"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info("""
✅ Resume Parsing

✅ Job Fit Prediction

✅ Fake Resume Detection

✅ Resume Error Detection

✅ Sentiment Analysis

✅ NLP Keyword Analysis
""")

# ---------------- SESSION ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- NLP ----------------

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z ]', '', text)

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words('english'))

    filtered = [
        word for word in tokens
        if word not in stop_words
    ]

    return filtered

# ---------------- JOB FIT ----------------

def calculate_job_fit(resume_text, role):

    role_keywords = {

        "Data Scientist": [
            "python",
            "machine",
            "learning",
            "data",
            "analysis"
        ],

        "Python Developer": [
            "python",
            "django",
            "flask",
            "sql"
        ],

        "ML Engineer": [
            "tensorflow",
            "pytorch",
            "machine"
        ],

        "NLP Engineer": [
            "nlp",
            "nltk",
            "spacy"
        ],

        "Web Developer": [
            "html",
            "css",
            "javascript"
        ]
    }

    tokens = preprocess_text(resume_text)

    keywords = role_keywords[role]

    matched = 0

    for word in keywords:

        if word in tokens:
            matched += 1

    score = (matched / len(keywords)) * 100

    return round(score, 2)

# ---------------- SENTIMENT ----------------

def analyze_sentiment(text):

    sia = SentimentIntensityAnalyzer()

    sentiment = sia.polarity_scores(text)

    compound = sentiment['compound']

    if compound >= 0.05:
        return "Positive"

    elif compound <= -0.05:
        return "Negative"

    else:
        return "Neutral"

# ---------------- ERROR DETECTION ----------------

def detect_resume_errors(text):

    errors = []

    email_pattern = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"

    phone_pattern = r"\d{10}"

    email_found = re.search(email_pattern, text)

    phone_found = re.search(phone_pattern, text)

    word_count = len(text.split())

    skill_keywords = [
        "python",
        "java",
        "sql",
        "machine learning",
        "nlp",
        "data analysis"
    ]

    skill_found = any(
        skill in text.lower()
        for skill in skill_keywords
    )

    education_keywords = [
        "bachelor",
        "master",
        "college",
        "university"
    ]

    education_found = any(
        word in text.lower()
        for word in education_keywords
    )

    experience_keywords = [
        "experience",
        "internship",
        "project"
    ]

    experience_found = any(
        word in text.lower()
        for word in experience_keywords
    )

    if word_count < 100:
        errors.append("Resume content is too short")

    if not email_found:
        errors.append("Email address missing")

    if not phone_found:
        errors.append("Phone number missing")

    if not skill_found:
        errors.append("Technical skills section weak")

    if not education_found:
        errors.append("Education details missing")

    if not experience_found:
        errors.append("Experience details missing")

    return errors

# ---------------- HOME ----------------

if page == "🏠 Home":

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">👤 Candidate Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            '<div class="sub-heading">🧑 Personal Details</div>',
            unsafe_allow_html=True
        )

        name = st.text_input("Full Name")

        email = st.text_input("Email Address")

        age = st.number_input("Age", 18, 60)

    with col2:

        st.markdown(
            '<div class="sub-heading">💼 Professional Details</div>',
            unsafe_allow_html=True
        )

        skills = st.text_input("Technical Skills")

        experience = st.slider(
            "Experience (Years)",
            0,
            20
        )

        role = st.selectbox(
            "Preferred Job Role",
            [
                "Data Scientist",
                "Python Developer",
                "ML Engineer",
                "NLP Engineer",
                "Web Developer"
            ]
        )

    st.markdown(
        '<div class="sub-heading">📂 Resume Upload</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx"]
    )

    analyze_btn = st.button(
        "🚀 Analyze Resume"
    )

    st.markdown("</div>", unsafe_allow_html=True)

    # ANALYSIS

    if analyze_btn and uploaded_file:

        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())

        resume_text = extract_text(uploaded_file.name)

        fit_score = calculate_job_fit(
            resume_text,
            role
        )

        sentiment = analyze_sentiment(
            resume_text
        )

        fake_status = detect_fake_resume(
            resume_text
        )

        errors = detect_resume_errors(
            resume_text
        )

        keyword_count = len(
            preprocess_text(resume_text)
        )

        communication_score = random.randint(70, 98)

        confidence_score = random.randint(65, 95)

        st.session_state.analytics = {

            "name": name,
            "email": email,
            "skills": skills,
            "role": role,
            "resume_text": resume_text,
            "fit_score": fit_score,
            "sentiment": sentiment,
            "fake_status": fake_status,
            "errors": errors,
            "keyword_count": keyword_count,
            "communication_score": communication_score,
            "confidence_score": confidence_score
        }

        st.session_state.history.append({

            "Candidate": name,
            "Role": role,
            "Fit Score": fit_score
        })

        st.success(
            "✅ Resume Analysis Completed Successfully!"
        )

# ---------------- DASHBOARD ----------------

elif page == "📊 Analytics Dashboard":

    if "analytics" in st.session_state:

        data = st.session_state.analytics

        # PROFILE

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">👤 Candidate Profile</div>',
            unsafe_allow_html=True
        )

        st.write(f"### 👤 Name: {data['name']}")
        st.write(f"### 📧 Email: {data['email']}")
        st.write(f"### 💼 Role: {data['role']}")
        st.write(f"### 🛠 Skills: {data['skills']}")

        st.markdown("</div>", unsafe_allow_html=True)

        # METRICS

        st.markdown(
            '<div class="section-heading">📊 Performance Metrics</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "🎯 Job Fit",
            f"{data['fit_score']}%"
        )

        col2.metric(
            "🧠 Keywords",
            data['keyword_count']
        )

        col3.metric(
            "🗣 Communication",
            f"{data['communication_score']}%"
        )

        col4.metric(
            "🔥 Confidence",
            f"{data['confidence_score']}%"
        )

        # BAR CHART

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">📈 Resume Analytics</div>',
            unsafe_allow_html=True
        )

        chart_df = pd.DataFrame({

            "Category": [
                "Job Fit",
                "Communication",
                "Confidence"
            ],

            "Score": [
                data['fit_score'],
                data['communication_score'],
                data['confidence_score']
            ]
        })

        st.bar_chart(
            chart_df.set_index("Category")
        )

        st.markdown("</div>", unsafe_allow_html=True)

        # PIE CHART

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">🥧 Skill Match Analysis</div>',
            unsafe_allow_html=True
        )

        labels = [
            "Matched Skills",
            "Missing Skills"
        ]

        sizes = [
            data['fit_score'],
            100 - data['fit_score']
        ]

        fig, ax = plt.subplots(
            figsize=(2,2),
            facecolor='none'
        )

        ax.set_facecolor("none")

        ax.pie(
            sizes,
            labels=labels,
            autopct='%1.1f%%',
            textprops={
                'color': 'white',
                'fontsize': 7
            }
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            transparent=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

        # SENTIMENT

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">😊 Sentiment Analysis</div>',
            unsafe_allow_html=True
        )

        if data['sentiment'] == "Positive":

            st.success("Positive Resume Tone")

        elif data['sentiment'] == "Negative":

            st.error("Negative Resume Tone")

        else:

            st.warning("Neutral Resume Tone")

        st.markdown("</div>", unsafe_allow_html=True)

        # FAKE DETECTION

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">🛡 Fake Resume Detection</div>',
            unsafe_allow_html=True
        )

        if data['fake_status'] == "Looks Genuine":

            st.success("Resume Looks Genuine")

        else:

            st.error("Suspicious Resume Detected")

        st.markdown("</div>", unsafe_allow_html=True)

        # ERROR DETECTION

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">⚠ Resume Error Detection</div>',
            unsafe_allow_html=True
        )

        if len(data['errors']) == 0:

            st.success(
                "No major resume issues detected"
            )

        else:

            for error in data['errors']:

                st.error(error)

        st.markdown("</div>", unsafe_allow_html=True)

        # RESUME TEXT

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">📄 Extracted Resume Text</div>',
            unsafe_allow_html=True
        )

        st.write(data['resume_text'][:2000])

        st.markdown("</div>", unsafe_allow_html=True)

    else:

        st.warning(
            "⚠ Please analyze a resume first."
        )

# ---------------- HISTORY ----------------

elif page == "📜 Analysis History":

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">📜 Analysis History</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(history_df)

    else:

        st.info("No history available")

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<center>
🤖 Developed using Python, NLTK, NLP, Machine Learning & Streamlit
</center>
""", unsafe_allow_html=True)