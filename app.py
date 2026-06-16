from flask import Flask, render_template, request, flash, redirect, url_for
import pickle
import os
import urllib.parse
import logging

app = Flask(__name__)
app.secret_key = "nexus_guard_super_secret"  # Needed for flash messages
logging.basicConfig(level=logging.INFO)

# Load model safely
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

model = None
vectorizer = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
    else:
        logging.warning("Model or vectorizer not found. Please train the model first.")
except Exception as e:
    logging.error(f"Error loading models: {e}")

def is_valid_url(url):
    """Check if the provided string is a reasonably formatted URL."""
    try:
        # Add a default scheme if missing so urlparse works correctly
        if not url.startswith(('http://', 'https://')):
            url_to_check = 'http://' + url
        else:
            url_to_check = url
            
        result = urllib.parse.urlparse(url_to_check)
        return all([result.scheme, result.netloc])
    except ValueError:
        return False

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    submitted_url = ""

    if request.method == "POST":
        submitted_url = request.form.get("url", "").strip()

        if not submitted_url:
            error = "Please enter a URL."
        elif not is_valid_url(submitted_url):
            error = "Invalid URL format. Please ensure it is a valid web address."
        elif model is None or vectorizer is None:
            error = "Model is not loaded. Please contact the administrator to train the model."
        else:
            try:
                # Transform input
                data = vectorizer.transform([submitted_url])
                prediction = model.predict(data)[0]

                if prediction == 1:
                    result = {
                        "status": "danger",
                        "message": "⚠️ Phishing Website Detected!",
                        "details": "This URL exhibits patterns commonly associated with malicious phishing attempts."
                    }
                else:
                    result = {
                        "status": "safe",
                        "message": "✅ Safe Website",
                        "details": "This URL appears to be safe and does not match our current phishing signatures."
                    }
            except Exception as e:
                logging.error(f"Prediction error: {e}")
                error = "An error occurred during prediction. Please try again."

    return render_template("index.html", result=result, error=error, submitted_url=submitted_url)

if __name__ == "__main__":
    # Use host='0.0.0.0' for standard deployment practice
    app.run(debug=True, host='0.0.0.0')