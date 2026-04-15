from flask import Flask, request, jsonify
from flask_cors import CORS
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from textblob import TextBlob

app = Flask(__name__)
CORS(app)

# ✅ Load spaCy
nlp = spacy.load("en_core_web_sm")

# ✅ Text Preprocessing
def preprocess(text):
    doc = nlp(text.lower())
    tokens = []
    for token in doc:
        if token.is_stop or token.is_punct:
            continue
        tokens.append(token.lemma_)
    return " ".join(tokens)

# ✅ Load dataset
with open("data.json") as f:
    data = json.load(f)

questions = [item["question"] for item in data]
answers = [item["answer"] for item in data]

# ✅ Clean questions
clean_questions = [preprocess(q) for q in questions]

# ✅ TF-IDF model
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,3))
X = vectorizer.fit_transform(clean_questions)

# ✅ Intent Detection
def detect_intent(text):
    text = text.lower()

    if any(word in text for word in ["how", "steps", "process"]):
        return "procedure"
    elif any(word in text for word in ["document", "required"]):
        return "documents"
    elif "apply" in text:
        return "application"
    elif "update" in text:
        return "update"
    elif "renew" in text:
        return "renewal"
    return "general"

# ✅ Keyword Extraction
def extract_keywords(text):
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if not token.is_stop and token.is_alpha]

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]
    text = user_input.lower()

    # ✅ Greeting
    if text in ["hi", "hello", "hey"]:
        return jsonify({
            "response": "Hello! I am SevaMitra 🤖. I help with PAN, Aadhaar, passport and other government services.",
            "intent": "greeting",
            "entities": []
        })

    # ✅ Sentiment Analysis
    sentiment = TextBlob(user_input).sentiment.polarity

    # ✅ Named Entity Recognition
    doc = nlp(user_input)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # ✅ Keywords + Intent
    keywords = extract_keywords(user_input)
    intent = detect_intent(user_input)

    # ✅ Detect service
    services = ["pan", "aadhaar", "aadhar", "ration", "voter", "passport", "income", "caste", "marks"]
    detected_service = None

    clean_input = preprocess(user_input)

    for s in services:
        if s in clean_input:
            detected_service = s
            break

    # ✅ Filter dataset based on service + intent
    filtered_q = []
    filtered_a = []

    for i, q in enumerate(questions):
        q_lower = q.lower()

        if detected_service and detected_service in q_lower:

            if intent == "documents" and "document" in q_lower:
                filtered_q.append(clean_questions[i])
                filtered_a.append(answers[i])

            elif intent == "application" and "apply" in q_lower:
                filtered_q.append(clean_questions[i])
                filtered_a.append(answers[i])

            elif intent == "update" and "update" in q_lower:
                filtered_q.append(clean_questions[i])
                filtered_a.append(answers[i])

            elif intent == "renewal" and "renew" in q_lower:
                filtered_q.append(clean_questions[i])
                filtered_a.append(answers[i])

            elif intent == "procedure" and ("how" in q_lower or "process" in q_lower):
                filtered_q.append(clean_questions[i])
                filtered_a.append(answers[i])

    # ✅ If no match → fallback
    if not filtered_q:
        filtered_q = clean_questions
        filtered_a = answers

    # ✅ Similarity matching
    user_vec = vectorizer.transform([clean_input])
    temp_X = vectorizer.transform(filtered_q)

    similarity = cosine_similarity(user_vec, temp_X)
    index = similarity.argmax()

    response = filtered_a[index]

    # ✅ Format response
    if intent in ["procedure", "update", "renewal"]:
        response = "Here are the steps:\n" + response

    if sentiment < 0:
        response = "I understand your concern.\n" + response

    return jsonify({
        "response": response,
        "intent": intent,
        "entities": entities
    })

if __name__ == "__main__":
    app.run(debug=True)