# Notes on Vector Search

An embedding maps text into a high-dimensional vector so that semantically
similar text ends up close together. Cosine similarity measures the angle
between two vectors, ignoring their magnitude, which is why we normalize
embeddings to unit length before storing them.

Retrieval-augmented generation retrieves the nearest chunks to a question and
feeds them to a language model as grounding context.
