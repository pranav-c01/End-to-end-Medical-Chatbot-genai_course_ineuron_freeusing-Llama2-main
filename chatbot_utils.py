import os,re
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from pinecone.exceptions import PineconeException
from langchain_core.runnables import RunnablePassthrough, RunnableLambda 
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

# --- Configuration ---
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
LLM_MODEL = "llama-3.1-8b-instant" # A fast Groq model

# --- RAG Chain Definition ---

SYSTEM_PROMPT = ('''
    You are an expert assistant for question-answering tasks. 
Use the following retrieved documents to answer the question. 
When referencing a document, use the format **[Source: page X]** where X is the page number found in the metadata of the document. 
If you cannot find the answer in the documents, state that you do not know. 
Keep the answer concise and well-referenced.

<documents>
{context}
</documents>

Answer the following question: {input}
'''
)

def format_docs_with_metadata(docs):
    # Format: "<document page=X index=Y>content...</document>"
    formatted_docs = []
    for i, doc in enumerate(docs):
        page_num = doc.metadata.get('page', 'N/A')
        # start_index = doc.metadata.get('start_index', 'N/A')

        # The page_content is the chunk of text that answers the question
        content = doc.page_content.replace('{', '{{').replace('}', '}}') # Escape braces for prompt

        formatted_docs.append(
            f"--- DOCUMENT CHUNK {i+1} (Source Page: {page_num}) ---\n{content}"
            
        )
    return "\n\n".join(formatted_docs)

def parse_answer_and_sources(llm_response: str) -> tuple[str, list]:
    """
    Parses the LLM's final answer string to extract the core answer 
    and a list of unique source citations using a simple regex split.
    """
    llm_response = llm_response.strip()
    # Regex captures the citation marker (**[Source: ... ]**)
    # source_pattern = r"(\*\*\[Source:.*?\]\*\*)"
    source_pattern = r"(\*\*\[Source:\s*page\s*\d+\]\*\*)"
    
    # Split the response by the pattern, keeping the delimiters (citations)
    parts = re.split(source_pattern, llm_response)
    
    clean_answer_parts = []
    citations = set()
    
    for part in parts:
        if part.startswith("**[Source:"):
            # This is a captured citation marker. Extract content inside.
            # Remove "**[Source:" from the start and "]**" from the end.
            citation_content = part[len("**[Source:"):-len("]**")]
            citations.add(citation_content.strip())
        elif part.strip():
            # This is clean answer text (non-empty)
            clean_answer_parts.append(part.strip())

    # Recombine the clean text parts with a space
    clean_answer = " ".join(clean_answer_parts)
    
    return clean_answer, list(citations)

def get_rag_chain():
    """Initializes and returns the complete RAG chain with source citation logic."""

    if not all([PINECONE_API_KEY, PINECONE_INDEX_NAME, GROQ_API_KEY, EMBEDDING_MODEL_NAME]):
        print("🔴 Environment variables not fully set. Please check your .env file.")
        return None

    try:
        #Initialize Groq LLM and Embeddings
        llm = ChatGroq(model=LLM_MODEL, temperature=0, groq_api_key=GROQ_API_KEY)
        
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}, 
            encode_kwargs={'normalize_embeddings': True}
        )

        # Connect to Pinecone Index and create Retriever
        pc = Pinecone(api_key=PINECONE_API_KEY)
        
        if PINECONE_INDEX_NAME not in [index.name for index in pc.list_indexes()]:
            print(f"🔴 Pinecone index '{PINECONE_INDEX_NAME}' does not exist. Please run 'python ingest.py' first.")
            return None
            
        vectorstore = PineconeVectorStore(
            index_name=PINECONE_INDEX_NAME, 
            embedding=embeddings
        )
        
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        
        # 3. Define Prompt
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{input}"),
            ]
        )

        rag_chain = (
            #Fetch raw context (docs) and question string in parallel
            {
                "context": itemgetter("input") | retriever, # 'context' key gets raw documents
                "input": itemgetter("input"),            # 'question' key gets the query string
            }
            #Format the context for the prompt (formatted_context key)
            | RunnablePassthrough.assign(
                formatted_context=lambda x: format_docs_with_metadata(x["context"])
            )
            #Pass everything to the LLM (Prompt uses formatted_context & question)
            | prompt
            | llm
            | StrOutputParser() 
        )
        
        return rag_chain

    except PineconeException as e:
        print(f"🔴 ERROR connecting to Pinecone: {e}")
        return None
    except Exception as e:
        print(f"🔴 An unexpected error occurred during chain initialization: {e}")
        return None


def format_response(result: dict) -> tuple[str, list]:
    """Extracts the answer and citation from the RAG chain's result."""
    answer = result.get('answer', "An unexpected error occurred while generating the answer.")
    
    source_documents = result.get('context', [])
    unique_sources = set()
    for doc in source_documents:
        source_name = doc.metadata.get('source')
        if source_name:
             unique_sources.add(source_name)
    
    return answer, list(unique_sources)

# Initialize the chain once for performance
rag_chain = get_rag_chain()

def query_rag_system(question: str) -> tuple[str, list]:
    """Public interface to query the RAG system."""
    global rag_chain 
    if not rag_chain:
        # Attempt to re-initialize if it failed earlier
        rag_chain = get_rag_chain() 
        if not rag_chain:
            return "The knowledge base is not ready. Please check your Pinecone and Groq setup and run 'python ingest.py' first.", []

    # Invoke the RAG chain (returns a single string)
    llm_response_string = rag_chain.invoke({"input": question})
    
    # Parse the string to separate the answer and the sources
    return parse_answer_and_sources(llm_response_string)




if __name__ == "__main__":
    if rag_chain:
        test_q = "What is acne?"
        print(f"Query: {test_q}")
        ans, sources = query_rag_system(test_q)
        print("-" * 50)
        print(f"Answer: {ans}")
        print(f"Sources used: {sources}")
        print("-" * 50)