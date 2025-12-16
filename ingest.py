import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from pinecone.exceptions import PineconeException

# --- Configuration ---
load_dotenv()
DATA_PATH = "knowledge_base"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
VECTOR_DIMENSION = 384 # Dimension for BAAI/bge-small-en-v1.5

def ingest_documents():
    """Loads documents, splits them, creates embeddings, and upserts to Pinecone."""
    
    if not all([PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_MODEL_NAME]):
        print("🔴 ERROR: Missing required variables in .env. Please check PINECONE_API_KEY, PINECONE_INDEX_NAME, and EMBEDDING_MODEL_NAME.")
        return

    #Initialize Pinecone Client
    print("Initializing Pinecone client...")
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
    except Exception as e:
        print(f"🔴 ERROR: Could not initialize Pinecone client. {e}")
        return
    
    #Setup/Create Index
    index_name = PINECONE_INDEX_NAME
    
    if index_name not in [index.name for index in pc.list_indexes()]:
        print(f"Creating new Pinecone index: {index_name} (Dimension: {VECTOR_DIMENSION})...")
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1") # Modify region/cloud if needed
        )
    else:
        print(f"Index '{index_name}' already exists. Proceeding with upsert.")

    #Load Documents
    print(f"Loading documents from {DATA_PATH}...")
    loader = DirectoryLoader(
        DATA_PATH, 
        glob="**/*",
        loader_cls=PyPDFLoader,
        silent_errors=True
    )
    documents = loader.load()
    
    if not documents:
        print("No documents found. Please add files to the 'knowledge_base/' directory.")
        return

    #Split Documents (Chunking)
    print(f"Loaded {len(documents)} total documents. Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    
    for chunk in chunks:
        if 'source' in chunk.metadata:
            chunk.metadata['source'] = os.path.basename(chunk.metadata['source'])

    print(f"Created {len(chunks)} text chunks for embedding.")
    
    #Create Embeddings and Upsert to Pinecone
    print(f"Initializing local embedding model ({EMBEDDING_MODEL_NAME})...")
    # Initialize a local HuggingFace Embedding Model
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'}, 
        encode_kwargs={'normalize_embeddings': True}
    )
    
    print("Creating embeddings and upserting to Pinecone...")
    # This step handles the embedding of chunks and uploading them to the Pinecone index
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=index_name 
    )

    print(f"\n✅ Ingestion complete! Knowledge Base ready in Pinecone index: {index_name}")

if __name__ == "__main__":
    # Create the knowledge_base directory if it doesn't exist
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created directory: {DATA_PATH}. Please place your documents here.")
    else:
        ingest_documents()