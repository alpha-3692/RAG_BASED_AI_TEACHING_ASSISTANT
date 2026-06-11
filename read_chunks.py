import requests
import os
import json
import pandas as pd

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
BATCH_SIZE = 20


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
        print("\nERROR RESPONSE:")
        print(data)
        raise Exception("Failed to generate embeddings")

    return data["embeddings"]


json_files = os.listdir("jsons")

my_dicts = []
chunk_id = 0

for json_file in json_files:
    print(f"\nCreating Embeddings for {json_file}")

    with open(os.path.join("jsons", json_file), "r", encoding="utf-8") as f:
        content = json.load(f)

    chunks = content["chunks"]
    texts = [chunk["text"] for chunk in chunks]

    print(f"Total Chunks: {len(texts)}")

    all_embeddings = []

    # Process in batches
    for start in range(0, len(texts), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(texts))
        batch = texts[start:end]

        print(
            f"Embedding batch {start // BATCH_SIZE + 1} "
            f"({start + 1}-{end})"
        )

        try:
            batch_embeddings = create_embedding(batch)
            all_embeddings.extend(batch_embeddings)

        except Exception as e:
            print(f"\nBatch failed: {e}")

            # Find exact chunk causing issue
            for idx, text in enumerate(batch):
                try:
                    create_embedding([text])
                except Exception as chunk_error:
                    print(
                        f"\nProblem chunk found!"
                        f"\nChunk Index: {start + idx}"
                        f"\nLength: {len(text)}"
                    )
                    print("\nFirst 500 chars:")
                    print(text[:500])
                    raise chunk_error

            raise e

    # Attach embeddings
    for i, chunk in enumerate(chunks):
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = all_embeddings[i]

        my_dicts.append(chunk)
        chunk_id += 1

print("\nCreating DataFrame...")

df = pd.DataFrame.from_records(my_dicts)

print(df.head())
print(f"\nTotal Chunks Processed: {len(df)}")

# Optional: Save embeddings
df.to_pickle("embeddings.pkl")

print("\nEmbeddings saved to embeddings.pkl")















