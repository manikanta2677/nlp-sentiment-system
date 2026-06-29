from flask import Flask, render_template, request
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

model = pickle.load(open("artifacts/sentiment_model.pkl", "rb"))

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

stats = {"total": 0, "positive": 0, "negative": 0}
history = []

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

# startup test
print("MODEL TEST:")
for t in ["worst movie ever i hated it", "this movie is amazing"]:
    c = clean_text(t)
    p = model.predict([c])[0]
    print(t, "=>", p)

@app.route("/")
def home():
    return render_template("home.html", result=None, stats=stats, history=history)

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["user_text"]
    cleaned = clean_text(text)

    prediction = model.predict([cleaned])[0]

    print("USER TEXT:", text)
    print("CLEANED:", cleaned)
    print("PREDICTION:", prediction)

    stats["total"] += 1

    if prediction == 0:
        result = "Negative 😞"
        stats["negative"] += 1
    else:
        result = "Positive 😊"
        stats["positive"] += 1

    history.insert(0, {"text": text, "result": result})
    history[:] = history[:5]

    return render_template("home.html", result=result, stats=stats, history=history)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=9000, debug=False)
    