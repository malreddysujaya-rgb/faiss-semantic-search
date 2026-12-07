
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from data.knowledge_base import knowledge_base


# ==========================================
# TASK 1: EMBEDDING GENERATION
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(knowledge_base)

print("\nTotal sentences:", len(knowledge_base))
print("Embedding matrix shape:", embeddings.shape)


# ==========================================
# TASK 2: BUILD FAISS INDEX
# ==========================================

embeddings = np.array(embeddings, dtype="float32")

# Normalize embeddings
faiss.normalize_L2(embeddings)

# Create FAISS index
index = faiss.IndexFlatL2(384)

# Add embeddings to index
index.add(embeddings)

print("\nFAISS Index created successfully!")
print("Total vectors stored:", index.ntotal)


# ==========================================
# TASK 3: SEMANTIC SEARCH
# ==========================================

def semantic_search(query, k=3):

    # Generate query embedding
    query_vector = model.encode([query])

    query_vector = np.array(query_vector, dtype="float32")

    # Normalize query embedding
    faiss.normalize_L2(query_vector)

    # Search in FAISS
    distances, indices = index.search(query_vector, k)

    # Display results
    print("\nSearch Results")
    print("-" * 90)
    print(f"{'Rank':<10}{'Score':<15}Matched Sentence")
    print("-" * 90)

    for rank, (distance, idx) in enumerate(
        zip(distances[0], indices[0]), start=1
    ):

        print(
            f"{rank:<10}{distance:<15.4f}"
            f"{knowledge_base[idx]}"
        )


# ==========================================
# TASK 4: INTERACTIVE COMMAND LINE INTERFACE
# ==========================================

print("\n" + "=" * 60)
print("       WELCOME TO SEMANTIC SEARCH ENGINE")
print("=" * 60)

print("\nSearch your knowledge base using natural language.")
print("Enter 'exit' to close the application.")


while True:

    query = input("\nEnter your question: ").strip()

    if query.lower() == "exit":

        print("\nThank you for using Semantic Search Engine!")
        break

    if not query:

        print("Please enter a valid question.")
        continue

    semantic_search(query)


