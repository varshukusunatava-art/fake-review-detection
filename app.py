import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Download stopwords
nltk.download('stopwords')

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

# Prediction function
def predict_review(review):
    review = preprocess(review)
    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)

    if prediction[0] == 1:
        return "✅ Genuine Review"
    else:
        return "❌ Fake Review"

# ================= UI =================

st.title("🛒 Fake Review Detection System")

st.write("Enter a product review to check whether it is Fake or Genuine")

user_input = st.text_area("Enter your review here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a review!")
    else:
        result = predict_review(user_input)
        st.success(f"Result: {result}")