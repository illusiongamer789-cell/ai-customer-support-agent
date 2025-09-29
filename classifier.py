import pandas as pd

# --- 1. Load the Data ---
# Load the dataset from the CSV file. We only need two columns:
# 'Product': This is our target category that we want to predict.
# 'Consumer complaint narrative': This is the text of the complaint.
print("Loading data...")
df = pd.read_csv(
    'complaints.csv', 
    usecols=['Product', 'Consumer complaint narrative'],
    dtype={'Product': 'category', 'Consumer complaint narrative': 'string'}
)

# --- 2. Clean the Data ---
# Remove rows where the complaint narrative is missing.
df.dropna(subset=['Consumer complaint narrative'], inplace=True)

# Let's see the most common product categories
print("Original product distribution:")
print(df['Product'].value_counts())
print("-" * 30)

# To make this a manageable project, let's focus on the top 5 most frequent product categories.
# This gives us a good, balanced dataset to start with.
top_5_products = df['Product'].value_counts().nlargest(5).index
df_filtered = df[df['Product'].isin(top_5_products)].copy() # Use .copy() to avoid SettingWithCopyWarning

# Convert the 'Product' column to a numerical format that ML models can use
df_filtered['product_id'] = df_filtered['Product'].cat.codes

# --- 3. Final Check ---
# Print the final distribution to see our clean dataset
print("Cleaned product distribution (Top 5):")
print(df_filtered['Product'].value_counts())
print("\nOur final dataset has {} rows.".format(len(df_filtered)))
print(df_filtered.head())
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- 4. Feature Extraction and Model Training ---
print("\nStarting model training...")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df_filtered['Consumer complaint narrative'],
    df_filtered['product_id'],
    test_size=0.2,       # Use 20% of the data for testing
    random_state=42,     # Ensures reproducible results
    stratify=df_filtered['product_id'] # Ensures the split has the same class distribution
)

# Create a TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(
    min_df=5,           # Ignore terms that appear in less than 5 documents
    max_df=0.7,         # Ignore terms that appear in more than 70% of documents
    stop_words='english',
    ngram_range=(1, 2)  # Consider both single words and two-word phrases
)

# Transform the training and testing data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Create and train the Logistic Regression model
model = LogisticRegression(
    max_iter=1000,       # Increase iterations for convergence
    random_state=42
)
model.fit(X_train_tfidf, y_train)

# --- 5. Evaluate the Model ---
# Make predictions on the test set
y_pred = model.predict(X_test_tfidf)

# Calculate and print the accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

# Print a detailed classification report
# First, get the mapping from product_id back to product name
id_to_product = df_filtered[['product_id', 'Product']].drop_duplicates().set_index('product_id')['Product']
target_names = [id_to_product[i] for i in sorted(id_to_product.index)]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))


# --- 6. Save the Model and Vectorizer ---
# We save the trained model and vectorizer so we can use them later in our Flask app
joblib.dump(model, 'complaint_classifier_model.pkl')
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')
print("\nModel and vectorizer saved to disk.")