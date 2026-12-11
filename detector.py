import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

# Sample Training Data (Real vs Fake News)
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

# Convert text into numbers using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Train Machine Learning Model
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X, y)

# Test with a new headline
def predict_news(headline):
    vec = vectorizer.transform([headline])
    prediction = model.predict(vec)
    return prediction[0]

if __name__ == "__main__":
    sample_news = "Scientists discover water molecules on the sunlit surface of the Moon."
    print(f"Headline: {sample_news}")
    print(f"Prediction: {predict_news(sample_news)}")
  
