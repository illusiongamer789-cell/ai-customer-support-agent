import joblib
from flask import Flask, request, jsonify, render_template

# --- Initialize the Flask App ---
app = Flask(__name__)

# --- Load the AI Models ---
print("Loading the classifier model...")
model = joblib.load('complaint_classifier_model.pkl')
print("Loading the TF-IDF vectorizer...")
vectorizer = joblib.load('tfidf_vectorizer.pkl')
print("Models loaded successfully.")

# Category mapping from the training script
id_to_product = {
    0: 'Credit reporting',
    1: 'Debt collection',
    2: 'Credit reporting, credit repair services, or other personal consumer reports',
    3: 'Mortgage',
    4: 'Student loan'
}

# --- Pre-written responses for each category ---
responses = {
    'Credit reporting': "Thank you for reaching out. Your complaint regarding credit reporting has been received and routed to our specialized credit services department for review.",
    'Debt collection': "We have received your complaint concerning debt collection. This matter is being forwarded to our compliance team, who will investigate the issue promptly.",
    'Credit reporting, credit repair services, or other personal consumer reports': "Thank you for your message. Your case has been assigned to a specialist in our consumer reports division who will be in touch with you shortly.",
    'Mortgage': "We've received your complaint regarding your mortgage. It has been escalated to our mortgage resolutions team for immediate attention.",
    'Student loan': "Thank you for contacting us about your student loan. Your ticket has been created and sent to our student financial services department for handling.",
    'Unknown Category': "Thank you for your feedback. Your complaint has been logged and will be directed to the appropriate department for review."
}

# --- Define the API Routes ---

@app.route('/')
def home():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives a complaint, classifies it, and provides a pre-written response."""
    if not request.json or 'complaint_text' not in request.json:
        return jsonify({'error': 'Missing complaint_text in request'}), 400

    complaint_text = request.json['complaint_text']

    # 1. Classify the complaint
    text_vectorized = vectorizer.transform([complaint_text])
    prediction_id = model.predict(text_vectorized)[0]
    category = id_to_product.get(prediction_id, "Unknown Category")

    # 2. Get the pre-written response
    ai_response = responses.get(category, responses['Unknown Category'])

    return jsonify({
        'category': category,
        'ai_response': ai_response
    })

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)