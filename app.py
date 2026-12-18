import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="AI Fake News Detector", page_icon="📰")
st.title("📰 AI Fake News Detector")
st.write("Enter a news headline or message below—AI will check whether it is Real or Fake!")

news_texts = [
    "ISRO successfully launches new communication satellite into orbit",
    "Reserve Bank of India announces new monetary policy rates today",
    "Government launches free skill development program for students",
    "Scientists discover new water ice deposits on the Moon",
    "Indian Railways introduces new Vande Bharat Express route",
    "WHO releases updated global health guidelines for seasonal flu",
    "SHOCKING: Drinking hot lemon water cures all diseases in 24 hours!",
    "WIN FREE IPHONE 16 NOW! Click this secret link before midnight!",
    "Aliens spotted landing in Mumbai and meeting local politicians!",
    "Government giving 50000 rupees free to every WhatsApp user forward now!",
    "Scientists confirm Earth will go completely dark for 6 days next week!",
    "Secret trick banks hate: Double your money overnight with zero risk!"
]

labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(news_texts)

model = LogisticRegression()
model.fit(X, labels)

user_news = st.text_area("Paste the News Headline or Forwarded Message here:", height=120)

if st.button("🔍 Check News"):
    if user_news.strip() == "":
        st.warning("Please enter or paste some news text first!")
    else:
        input_vec = vectorizer.transform([user_news])
        prediction = model.predict(input_vec)[0]
        confidence = max(model.predict_proba(input_vec)[0]) * 100

        if prediction == 1:
            st.success(f"✅ This news appears to be **REAL**! (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"🚨 Warning! This news appears to be **FAKE / Clickbait**! (Confidence: {confidence:.1f}%)")

            
          
