from flask import Flask, render_template, request
import joblib
import string
import nltk
from nltk.corpus import stopwords

# Download stopwords
nltk.download("stopwords")

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Stop words
stop_words = set(stopwords.words("english"))

# Prediction history
history = []

# Dashboard counters
real_count = 0
fake_count = 0


# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template(
        "index.html",
        history=history,
        real_count=real_count,
        fake_count=fake_count
    )


# -----------------------------
# About Page
# -----------------------------
@app.route("/about")
def about():
    return render_template("about.html")


# -----------------------------
# Predict From Text
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    global real_count, fake_count

    news = request.form["news"]

    # Check for empty input
    if not news.strip():
        return render_template(
            "index.html",
            prediction="Please enter a valid news article.",
            confidence=0,
            color="orange",
            news="",
            history=history,
            real_count=real_count,
            fake_count=fake_count
        )

    cleaned = clean_text(news)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = round(max(probability) * 100, 2)

    if prediction == 1:
        result = "Real News"
        color = "green"
        real_count += 1
    else:
        result = "Fake News"
        color = "red"
        fake_count += 1

    history.insert(0, result)

    if len(history) > 5:
        history.pop()

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        color=color,
        news=news,
        history=history,
        real_count=real_count,
        fake_count=fake_count
    )


# -----------------------------
# Predict From Uploaded File
# -----------------------------
@app.route("/upload", methods=["POST"])
def upload():

    global real_count, fake_count

    file = request.files["file"]

    if file.filename == "":
        return "No file selected"

    text = file.read().decode("utf-8")

    cleaned = clean_text(text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = round(max(probability) * 100, 2)

    if prediction == 1:
        result = "Real News"
        color = "green"
        real_count += 1
    else:
        result = "Fake News"
        color = "red"
        fake_count += 1

    history.insert(0, result)

    if len(history) > 5:
        history.pop()

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        color=color,
        news=text,
        history=history,
        real_count=real_count,
        fake_count=fake_count
    )


# -----------------------------
# Run Flask App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)