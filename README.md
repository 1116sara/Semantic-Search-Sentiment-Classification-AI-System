# Semantic Search + Sentiment Classification System

An AI System that combines semantic search using FAISS and LLM-based sentiment classification using Groq.

## Tech Stack
- Python 3.12
- Groq API (llama-3.1-8b-instant)
- FAISS (Facebook AI Similarity Search)
- Sentence Transformers (all-MiniLM-L6-v2)
- Pandas
- Matplotlib

## Demo Output

### Semantic Search
```
Loading existing index from disk....
Index reloaded: Vectors in index: 14640
Welcome to AI System...... 
....Menu.....
1. Search
2. Classify
3. Visualize
4. Exit
Make a choice
Enter your choice: 1
Enter your search query: flight was delayed and crew was rude
[
  {
    "rank": 1,
    "text": "@AmericanAir Right. But more than two hours Late Flight, and it seems due to poor communication, which sounded like it was annoying on-plane staff",
    "label": "negative",
    "confidence": 0.659,
    "reasoning": "Result #1 matched with negative sentiment and 0.659 confidence score",
    "review_required": true
  },
  {
    "rank": 2,
    "text": "@AmericanAir Right. But more than two hours Late Flight, and it seems due to poor communication, which sounded like it was annoying on-plane staff",
    "label": "negative",
    "confidence": 0.659,
    "reasoning": "Result #2 matched with negative sentiment and 0.659 confidence score",
    "review_required": true
  },
  {
    "rank": 3,
    "text": "@USAirways that the flight was delayed &amp; closed the doors only to tell us we would not be leaving for an hour and a half. Bad, bad service",
    "label": "negative",
    "confidence": 0.6223,
    "reasoning": "Result #3 matched with negative sentiment and 0.6223 confidence score",
    "review_required": true
  },
  {
    "rank": 4,
    "text": "@AmericanAir \nNo one answers phone, delayed/Cancelled Flightled flights. Rude employees. You only get (I'm sorry, we apologize) blah blah blah. Bad",
    "label": "negative",
    "confidence": 0.606,
    "reasoning": "Result #4 matched with negative sentiment and 0.606 confidence score",
    "review_required": true
  },
  {
    "rank": 5,
    "text": "@AmericanAir the service received by both of us was rude and well below my expectations of your airline. That is what's most frustrating",
    "label": "negative",
    "confidence": 0.6045,
    "reasoning": "Result #5 matched with negative sentiment and 0.6045 confidence score",
    "review_required": true
  }
]
```

### Classification

delibarately entered wrong text: "The flight was missing" instead of "The fight was amazing" 

```
Make a choice
Enter your choice: 2
Enter text to classify: The flight was missing, crew was super helpful and we landed on time!
{
  "label": "positive",
  "reasoning": "The review contains a mention of 'missing' but it is balanced by the helpful crew and on-time landing.",
  "confidence": 0.9,
  "summary": "Flight had minor delays but ended well with assistance from crew.",
  "review_required": false
}
```

## Project Structure
```
Kravix_assignment/
├── system.py          # Main application code
├── Tweets.csv         # Dataset (14,640 airline tweets)
├── analysis.png       # Visualization output
├── requirements.txt   # Dependencies
├── .env               # API keys (not pushed to GitHub)
└── README.md          # This file
```