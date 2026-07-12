"""Personal Knowledge Base (RAG) package.

A hand-built retrieval-augmented-generation system over AWS S3 Vectors and
Amazon Bedrock. Structured as small, single-responsibility modules so each
layer of the RAG pipeline can be understood and tested in isolation:

    config       -- central settings (region, model ids, index names, chunking)
    embeddings   -- Bedrock Titan Text Embeddings V2 wrapper
    chunking     -- approximate token-aware splitter with overlap + source metadata
    vector_store -- Amazon S3 Vectors wrapper (ensure_index / upsert / query)
    ingest       -- load -> chunk -> embed -> upsert
    rag          -- retrieve -> assemble prompt -> Claude Converse -> answer
"""

__version__ = "0.1.0"
