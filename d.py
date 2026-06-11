import requests
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
BATCH_SIZE = 20
EMBEDDINGS_FILE = "embeddings.joblib"


def create_embedding(text_list):
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "input": text_list
        },
        timeout=300
    )

    data = r.json()

    if "embeddings" not in data:
        print("\nOllama Error:")
        print(data)
        raise Exception("Failed to generate embeddings")

    return data["embeddings"]


# ==========================================
# CREATE EMBEDDINGS ONLY IF NOT SAVED
# ==========================================
if os.path.exists(EMBEDDINGS_FILE):

    print("Loading embeddings from disk...")
    df = joblib.load(EMBEDDINGS_FILE)

else:

    print("Creating embeddings...")

    jsons = os.listdir("jsons")

    my_dicts = []
    chunk_id = 0

    for json_file in jsons:

        print(f"Creating Embeddings for {json_file}")

        with open(
            os.path.join("jsons", json_file),
            "r",
            encoding="utf-8"
        ) as f:
            content = json.load(f)

        chunks = content["chunks"]
        texts = [c["text"] for c in chunks]

        all_embeddings = []

        for start in range(0, len(texts), BATCH_SIZE):

            batch = texts[start:start + BATCH_SIZE]

            embeddings = create_embedding(batch)

            all_embeddings.extend(embeddings)

        for i, chunk in enumerate(chunks):

            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = all_embeddings[i]

            my_dicts.append(chunk)

            chunk_id += 1

    df = pd.DataFrame.from_records(my_dicts)

    joblib.dump(df, EMBEDDINGS_FILE)

    print(f"\nEmbeddings saved to {EMBEDDINGS_FILE}")

print(f"\nTotal Chunks Loaded: {len(df)}")

# ==========================================
# QUERY
# ==========================================
incoming_query = input("\nAsk a Question: ")

question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"].values),
    [question_embedding]
).flatten()

print("\nSimilarity Scores:")
print(similarities)

top_results = 3

max_indx = similarities.argsort()[::-1][:top_results]

print("\nTop Indexes:")
print(max_indx)

new_df = df.iloc[max_indx]

print("\nTop Results:")
print(new_df[["title", "number", "text"]])