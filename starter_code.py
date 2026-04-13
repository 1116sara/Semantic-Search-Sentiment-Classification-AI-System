
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("sample_reviews_dataset.csv")

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LogisticRegression()
model.fit(X_train, y_train)

# Semantic search function
def search(query):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, X)
    top_indices = similarity.argsort()[0][-5:][::-1]
    return df.iloc[top_indices]

# Prediction function
def predict(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = max(model.predict_proba(vec)[0])
    return {
        "label": pred,
        "confidence": float(prob),
        "review_required": prob < 0.8
    }

# Example usage
if __name__ == "__main__":
    query = input("Enter query: ")
    print(search(query))
    print(predict(query))
