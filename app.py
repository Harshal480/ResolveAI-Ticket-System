from flask import Flask, render_template, request
import joblib
import google.generativeai as genai

# Flask app
app = Flask(__name__)

# Load trained ML model
classifier = joblib.load("model.pkl")

# Configure Gemini API
genai.configure(api_key="YOUR_API_KEY")

# Load Gemini model
model = genai.GenerativeModel("models/gemini-2.5-flash")

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    # Get user ticket
    ticket = request.form["ticket"]

    # Predict category
    prediction = classifier.predict([ticket])

    category = prediction[0]

    # Prompt for Gemini
    prompt = f"""
    You are a professional customer support assistant.

    Customer Issue:
    {ticket}

    Predicted Category:
    {category}

    Generate a professional and polite customer support reply in 3-4 lines.
    """

    # Generate AI reply
    response = model.generate_content(prompt)

    reply = response.text

    # Return results
    return render_template(
        "index.html",
        category=category,
        reply=reply
    )

# Run app
if __name__ == "__main__":
    app.run(debug=True)