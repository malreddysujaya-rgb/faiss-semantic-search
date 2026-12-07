
# FAISS Semantic Search – Reflection Answers

## Q1. What is the difference between IndexFlatL2 and IndexFlatIP in FAISS? When would you use each?

**IndexFlatL2:**
- Uses Euclidean distance (L2 distance) to measure similarity between vectors.
- Returns the nearest vectors based on the smallest distance.
- Lower distance indicates greater similarity.
- Performs exact nearest-neighbour search.

**IndexFlatIP:**
- Uses Inner Product to measure similarity between vectors.
- Returns vectors with the highest inner product scores.
- Higher scores indicate greater similarity.
- Can be used for cosine similarity when vectors are normalized.

**When to use them:**

- Use IndexFlatL2 when you want to compare vectors using Euclidean distance.
- Use IndexFlatIP when you want to calculate inner product or cosine similarity using normalized embeddings.

---

## Q2. Why do we normalize embeddings before adding to FAISS when we want cosine similarity?

Normalization converts each embedding vector into a unit vector with a magnitude of 1.

Cosine similarity measures the angle between two vectors rather than their magnitudes.

When embeddings are normalized:

- Vector magnitudes become equal to 1.
- Similarity comparison focuses on the direction of vectors.
- Inner product becomes equivalent to cosine similarity.
- L2 distance ranking also becomes equivalent to cosine similarity ranking.

In our assignment, we use:

```python
faiss.normalize_L2(embeddings)
```

We normalize both the knowledge base embeddings and query embeddings to ensure consistent similarity comparisons.

---

## Q3. FAISS uses ANN (Approximate Nearest Neighbour) search. What does "approximate" mean here and why is it acceptable?

Approximate Nearest Neighbour (ANN) search finds vectors that are very close to the query vector without necessarily checking every vector to guarantee the exact nearest neighbours.

**What does approximate mean?**

- It may return highly similar vectors instead of the mathematically exact nearest vectors.
- It reduces search time for large datasets.
- It can improve search efficiency when working with millions of vectors.

**Why is it acceptable?**

- It provides faster search results.
- It reduces computational requirements.
- It works efficiently with large-scale vector databases.
- Small differences in ranking are often acceptable when retrieved results are still relevant.

**Important note:**

FAISS provides both exact and approximate search methods.

In this assignment, we use `IndexFlatL2`, which performs exact nearest-neighbour search rather than approximate search.

Other FAISS index types, such as IVF and HNSW, can support approximate nearest-neighbour search.

---

## Conclusion

Through this assignment, I learned how to generate sentence embeddings using Sentence Transformers, build a FAISS vector index, normalize embeddings, perform semantic similarity searches, and develop an interactive command-line search application.

This assignment helped me understand the fundamentals of vector search and how semantic retrieval is used in real-world Retrieval-Augmented Generation (RAG) systems.
