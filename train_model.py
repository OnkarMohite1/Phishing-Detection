import pickle
import csv
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

DATASET_FILE = "dataset.csv"
urls = []
labels = []

# Check if a real dataset exists
if os.path.exists(DATASET_FILE):
    print(f"Loading dataset from {DATASET_FILE}...")
    try:
        with open(DATASET_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'url' in row and 'label' in row:
                    urls.append(row['url'])
                    labels.append(int(row['label']))
                else:
                    print("Error: dataset.csv must contain 'url' and 'label' columns.")
                    exit(1)
    except Exception as e:
        print(f"Error reading dataset: {e}")
        exit(1)
else:
    print("Warning: No dataset.csv found. Using small demo dataset.")
    print("Please provide a dataset.csv with 'url' and 'label' columns for better results.")
    # A slightly expanded demo dataset
    urls = [
        "http://login-secure-bank.com",
        "https://google.com",
        "http://verify-paypal-account.com",
        "https://github.com",
        "http://update-bank-info.xyz",
        "https://linkedin.com",
        "http://free-netflix-subscription.com",
        "https://apple.com"
    ]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = phishing, 0 = safe

if not urls:
    print("No data to train on!")
    exit(1)

print(f"Training on {len(urls)} samples...")

# Convert text -> numbers
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(urls)

# Train model - Switched to RandomForest for better tabular/text performance
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, labels)

# Save model + vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved successfully!")