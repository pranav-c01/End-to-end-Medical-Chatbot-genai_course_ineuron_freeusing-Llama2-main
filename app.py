import streamlit as st
from chatbot_utils import query_rag_system

# --- Streamlit Setup ---
st.set_page_config(page_title="Knowledge-Base Chatbot (Groq & Pinecone)", layout="wide")
st.title("⚡ Knowledge-Base Chatbot with Source Citations (Groq & Pinecone)")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I can answer questions using my internal knowledge base in Pinecone. Ask away!"}
    ]

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input Handler ---
if prompt := st.chat_input("Ask a question about the documents..."):
    # Add user message to chat history and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response from RAG system
    with st.chat_message("assistant"):
        # The image tag helps illustrate the RAG process visually, which is a key concept here.
        st.markdown("") 
        with st.spinner("Searching Pinecone (HuggingFace Embeddings) and generating answer with Groq..."):
            # Get the answer and the list of unique sources
            answer,sources = query_rag_system(prompt)
            # print(answer)
            
            # 1. Display the Core Answer
            st.markdown(answer)
            
            # 2. Display the Citations clearly
            source_text = " | ".join(f"`{s}`" for s in sources) if sources else "No sources cited (Out of scope/unavailable information)."
            st.info(f"**Citations:** {source_text}")
            
            # Store the full response for history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": f"{answer}\n\n**Citations:** {source_text}" 
            })

# --- Sidebar for Instructions ---
with st.sidebar:
    st.header("Setup & Run Instructions (Groq + Pinecone)")
    st.markdown("""
    **1. Project Setup**
    * Install dependencies: `pip install -r requirements.txt`
    * Update all API keys and names in your `.env` file.
    * Place your PDF/TXT knowledge documents in the `knowledge_base/` folder.

    **2. Ingestion (Run Once)**
    ```bash
    python ingest.py
    ```
    This uses the local HuggingFace model to create the **384-dimension** Pinecone index.

    **3. Run Chatbot**
    ```bash
    streamlit run app.py
    ```
    """)
    st.info("This RAG application uses a cloud-based LLM (Groq) for fast response and a local embedding model (HuggingFace BGE) for cost control, demonstrating a flexible architecture.")