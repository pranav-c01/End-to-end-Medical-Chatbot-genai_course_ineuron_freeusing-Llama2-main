# 🚀 Knowledge Base Chatbot (Groq & Pinecone RAG)

This project implements a Retrieval-Augmented Generation (RAG) system
using Streamlit and LangChain Expression Language (LCEL) to provide
accurate, sourced answers from a private knowledge base. It leverages
the speed of **Groq** for LLM inference and **Pinecone** for efficient
vector storage.




## 1. Features

- **Fast Inference:** Uses the **Groq LPU** for extremely fast LLM
  responses (`llama-3.1-8b-instant`).
- **Cost-Effective Embeddings:** Utilizes a local **HuggingFace
  Embedding Model** (e.g., `BAAI/bge-small-en-v1.5`) for embedding,
  avoiding API costs for data ingestion.
- **Accurate Source Citations:** Answers are derived from retrieved
  documents, and the final response is parsed to cleanly display sources
  (e.g., `page 50`) separately from the answer text.
- **Streamlit Interface:** Provides a user-friendly chat interface for
  interaction.

## 2. Setup Instructions

### Prerequisites

You must have:

1.  A **Groq API Key** (for LLM inference).
2.  A **Pinecone API Key** (for vector database access).
3.  **Python 3.10+** environment.

### Environment Variables

Create a file named `.env` in the project root directory and fill in
your credentials:

``` ini
# --- Groq ---
GROQ_API_KEY="YOUR_GROQ_API_KEY_HERE"

# --- Pinecone ---
PINECONE_API_KEY="YOUR_PINECONE_API_KEY_HERE"
PINECONE_INDEX_NAME="knowledge-bot-index" # Must match the index name used in ingest.py

# --- Embedding Model ---
EMBEDDING_MODEL_NAME="BAAI/bge-small-en-v1.5"
```

### Installation

1.  Clone the repository and navigate to the project directory.
2.  Install all required Python packages:

``` bash
pip install -r requirements.txt
# Key packages include: python-dotenv, langchain-pinecone, langchain-groq,
# pinecone-client, pypdf, streamlit, sentence-transformers, langchain-classic
```

## 3. Ingesting Data (Run Once)

This step builds and populates the vector index in Pinecone.

1.  Place your source documents (PDFs, TXT files, etc.) inside the
    `knowledge_base/` directory.
2.  Run the ingestion script:

``` bash
python ingest.py
```


This script uses the local `HuggingFaceEmbeddings` model
(`BAAI/bge-small-en-v1.5`) to create the **384-dimension** vectors,
which are then uploaded to the Pinecone index specified in your `.env`.
::::

## 4. How to Run the Chatbot

After successful ingestion, start the Streamlit application:

``` bash
streamlit run app.py
```

The application will launch in your default web browser (typically
`http://localhost:8501`).

## 5. Assumptions Made

- **Dependency on Ingestion:** The chatbot requires the Pinecone index
  (`knowledge-bot-index`) to be successfully created and populated via
  `ingest.py`. If the index is not found, the chatbot will display an
  error message.
- **Citation Format Adherence:** The custom string parsing logic in
  `chatbot_utils.py` relies on the Groq LLM strictly adhering to the
  prompt\'s instruction to use the format `**[Source: page X]**`.
- **Metadata Availability:** Documents must have accessible `page` and
  `source` metadata fields populated during the ingestion process for
  accurate citation.
- **LangChain Classic:** The project uses components from
  `langchain-classic` and `langchain-core` for building the LCEL chain.

## 6. Sample Questions and Expected Behavior

The chatbot is designed to separate the core answer from the source list for clear verification.

| Sample Question | Expected Core Answer | Expected Citation Section |
| :--- | :--- | :--- |
| **define Acetaminophen** | Acetaminophen is a medicine used to relieve pain and reduce fever. | `(Page: 10)` |
| **how to treat acne** | According to the documents, the treatment for acne consists of reducing sebum production, removing dead skin cells, and killing bacteria with topical drugs and oral medications. The choice of treatment depends on whether the acne is mild, moderate, or severe. Mild treatment: Topical tretinoin, benzoyl peroxide, etc. Severe treatment: Isotretinoin, corticosteroid injection, etc. General recommendation: Avoid picking, reduce stress, use noncomedogenic products, eat a well-balanced diet. | ` (Page: 5)` |