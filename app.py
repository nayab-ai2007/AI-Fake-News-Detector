import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

st.set_page_config(page_title="AI Fake News Detector", page_icon="📰")
st.title("📰 AI Fake News Detector")
st.write("Koi bhi news headline neeche likhein aur check karein ki woh REAL hai ya FAKE!")

# Training Data
data = {
    'text': [
        "ISRO successfully launched Chandrayaan-3 into lunar orbit.",
        "Reserve Bank of India keeps repo rate unchanged at 6.5 percent.",
        "Drinking hot lemon water cures all types of cancer in 24 hours!",
        "Aliens landed in Mumbai and took over the railway station last night.",
        "Government announces new scholarship scheme for engineering students.",
        "Free iPhone 16 for everyone who shares this WhatsApp message to 10 groups!"
    ],
    'label': ['REAL', 'REAL', 'FAKE', 'FAKE', 'REAL', 'FAKE']
}

df = pd.DataFrame(data)
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X = vectorizer.fit_transform(df['text'])
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X, df['label'])

# User Input Box
headline = st.text_area("Yahan News Headline likhein:", placeholder="Example: Scientists discover water on the Moon...")

if st.button("Check News 🔍"):
    if headline.strip() == "":
        st.warning("Pehle koi news headline likhein!")
    else:
        vec = vectorizer.transform([headline])
        prediction = model.predict(vec)[0]
        if prediction == 'REAL':
            st.success("✅ Yeh news REAL lag rahi hai!")
        else:
            st.error("🚨 Savdhaan! Yeh news FAKE lag rahi hai!")
          
