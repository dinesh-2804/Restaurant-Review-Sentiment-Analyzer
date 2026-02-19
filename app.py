import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# ==========================
# LOAD MODEL & VECTORIZER
# ==========================
model = pickle.load(open("Sentiment Analysis.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

# ==========================
# CLEAN TEXT FUNCTION
# ==========================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]

    return " ".join(words)

# ==========================
# STREAMLIT UI - ENHANCED DESIGN
# ==========================
st.set_page_config(page_title="Sentiment Analysis", page_icon="🍽️", layout="wide")

# Header Section
col1, col2 = st.columns([3, 1])
with col1:
    st.title("🍽️ Restaurant Review Sentiment Analyzer")
    st.markdown("*Analyze customer reviews with AI-powered sentiment detection*")

# Main Container with Better Styling
st.markdown("---")

# Input Section
with st.container():
    st.subheader("📝 Enter Your Review")
    review_input = st.text_area(
        "Share your restaurant experience:",
        height=120,
        placeholder="Type your review here... (minimum 10 characters)"
    )

# Prediction Section
with st.container():
    col1, col2, col3 = st.columns([2, 1, 2])
    
    with col2:
        predict_button = st.button("🔍 Analyze", use_container_width=True)
    
    if predict_button:
        if review_input.strip() == "" or len(review_input.strip()) < 10:
            st.warning("⚠️ Please enter a meaningful review (at least 10 characters).")
        else:
            with st.spinner("Analyzing sentiment..."):
                clean = clean_text(review_input)
                vec = vectorizer.transform([clean])
                pred = model.predict(vec)[0]
            
            # Results Section with Better Styling
            st.markdown("---")
            st.subheader("📊 Analysis Result")
            
            if pred == 1:
                col1, col2 = st.columns(2)
                with col1:
                    st.success("✅ Positive Review", icon="😊")
                with col2:
                    st.metric("Sentiment Score", "Positive", "+1")
                st.balloons()
            else:
                col1, col2 = st.columns(2)
                with col1:
                    st.error("❌ Negative Review", icon="😞")
                with col2:
                    st.metric("Sentiment Score", "Negative", "-1")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>Powered by Naive Bayes Classifier</p>",
    unsafe_allow_html=True
)