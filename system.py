import os
import json
import faiss
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

# -----Configuration-----
CONFIDENCE_THRESHOLD = 0.80
EMBED_MODEL = "all-MiniLM-L6-v2" # Sentence Transformer
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(SCRIPT_DIR,"reviews.index")
GROQ_MODEL = "llama-3.1-8b-instant"

embed_model = SentenceTransformer(EMBED_MODEL)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# -----Functions------
#-----Loading Data-----
def load_data():
    df = pd.read_csv('Tweets.csv')
    df = df[['text', 'airline_sentiment']].rename(columns={'airline_sentiment':'label'})
    df = df.dropna()
    return df

#-----Loading_or_building_index-----
def load_build_index(df):
    if os.path.exists(INDEX_PATH):
        print("Loading existing index from disk....")
        loaded_index = faiss.read_index(INDEX_PATH)
        print(f"Index reloaded: Vectors in index: {loaded_index.ntotal}")
        return loaded_index
    else:
        print("No index found. Building from scratch...")
        dataset_vectors = embed_model.encode(df['text'].tolist(), show_progress_bar=True)
        dataset_vectors = dataset_vectors.astype(np.float32)
        dimension = dataset_vectors.shape[1]
        new_index = faiss.IndexFlatL2(dimension)
        print(f"Index created...Vectors in index:{new_index.ntotal}")

        new_index.add(dataset_vectors)
        print(f"Vectors added to index. Vectors in index: {new_index.ntotal}")

        faiss.write_index(new_index, INDEX_PATH)
        print(f"Index saved. Vectors stored: {new_index.ntotal}")

        return new_index

#-----Semantic Search-----
def search(query, index, df, top_k=5):
    query_vector = embed_model.encode([query]).astype(np.float32)
    distances, indices = index.search(query_vector, top_k)
    results = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        confidence = 1/(1+dist)
        results.append({
            "rank": rank,
            "text": df.iloc[idx]['text'],
            "label": df.iloc[idx]['label'],
            "confidence": round(float(confidence), 4),
            "reasoning": f"Result #{rank} matched with {df.iloc[idx]['label']} sentiment and {round(float(confidence), 4)} confidence score",
            "review_required": bool(confidence < CONFIDENCE_THRESHOLD)
        })
    if not results:
        return "No relevant results found"
    return results



# -----Classification-----
def classify(text, client):
    response = client.chat.completions.create(
        model = GROQ_MODEL,
        messages = [
            {"role": "system", "content": """You are a sentiment analysis engine. 
            Return only valid raw JSON with no markdown, no backticks, no explanation. 
            Nothing except the JSON object with exactly these fields:
            label: exactly one of: positive, negative, neutral
            reasoning: one sentence explaining the classification
            confidence: float between 0 and 1
            summary: one line summary of the review
            review_required: true if confidence < 0.80"""},

            {"role": "user", "content": text}

        ]
    )
    raw = response.choices[0].message.content
    if not raw.strip():
        return {"label": "unknown", "confidence": 0.0, "reasoning": "Empty response", "summary": "", "review_required": True}
    results = json.loads(raw)
    results["review_required"] = results["confidence"] < CONFIDENCE_THRESHOLD
    return results

#-----Visualize-----
def visualize(df,index):
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    sample = df.sample(200, random_state =42)
    vectors = embed_model.encode(sample['text'].tolist()).astype(np.float32)
    distances, _ = index.search(vectors,2)
    confidence = [1/(1 + d[1]) for d in distances]

    # chart-1 class distribution.
    class_counts = df['label'].value_counts()
    axes[0].bar(class_counts.index, class_counts.values, color=['red','blue','green'])
    axes[0].set_title('Class Distribution')
    axes[0].set_xlabel('Sentiment')
    axes[0].set_ylabel('Count')

    #chart-2
    axes[1].hist(confidence, bins=10, color='blue', edgecolor='black')
    axes[1].axvline(x=0.80, color='red', linestyle='--', label='Threshold')
    axes[1].set_title('Confidence Distribution')
    axes[1].set_xlabel('Confidence Score')
    axes[1].set_ylabel('Number of Reviews')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig('analysis.png')
    plt.show()

def run_cli(index, df, client):

    while True:
        print("Welcome to AI System...... ")
        print("....Menu.....")
        print("1. Search")
        print("2. Classify")
        print("3. Visualize")
        print("4. Exit")
        print("Make a choice")
        choice = input("Enter your choice: ").strip()

        if choice == "1":
            query = input("Enter your search query: ")
            results = search(query, index, df)
            print(json.dumps(results, indent=2))
        elif choice == "2":
            text = input("Enter text to classify: ")
            results = classify(text, client)
            print(json.dumps(results,indent=2))
        elif choice == "3":
            visualize(df, index)
        elif choice == "4":
            break
        else:
            print("Invalid input. Please enter valid input.")
    
if __name__ == "__main__":
    df = load_data()
    index = load_build_index(df)
    run_cli(index, df, client)
