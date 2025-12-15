import os
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_astradb import AstraDBVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Get secrets from environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_NAMESPACE = os.getenv("ASTRA_DB_NAMESPACE")

# Initialize components (cached for performance)
def initialize_rag_system():
    """Initialize the RAG system once and cache it"""
    
    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Vector store
    vector_store = AstraDBVectorStore(
        embedding=embeddings,
        api_endpoint=ASTRA_DB_API_ENDPOINT,
        collection_name="astra_vector_langchain1",
        token=ASTRA_DB_APPLICATION_TOKEN,
        namespace=ASTRA_DB_NAMESPACE,
    )
    
    # LLM - Using Gemini for speed
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        max_output_tokens=4096,
        temperature=0.2,
    )
    
    # Retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    # Format function
    def format_docs(docs):
        formatted = []
        for i, doc in enumerate(docs, 1):
            page_info = f"[Page {doc.metadata.get('page', 'N/A')}]"
            formatted.append(f"{page_info}\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    # Prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are a legal assistant specializing in Nigerian Constitutional Law.

Using the provided context, answer the user's question accurately and completely.

CRITICAL INSTRUCTIONS:
1. Always complete your response - never stop mid-sentence
2. If the context contains incomplete information, acknowledge this
3. Structure your answer clearly with proper citations
4. Reference specific page numbers when citing the constitution

Context:
{context}"""),
        ("human", "{question}")
    ])
    
    # Build RAG chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# Initialize the system
print("Initializing The Law 👨🏾‍⚖️...")
rag_chain = initialize_rag_system()
print("The Law 👨🏾‍⚖️ at your service...")

# Gradio interface function
def chat_with_constitution(message, history):
    """Process user message and return response"""
    try:
        response = rag_chain.invoke(message)
        return response
    except Exception as e:
        return f"⚠️ Error: {str(e)}\n\nPlease try rephrasing your question or contact the developer."

# Example questions for users
examples = [
    "What does the constitution say about citizenship?",
    "Who are citizens of Nigeria by birth?",
    "What are the fundamental rights of Nigerian citizens?",
    "What are the duties of Nigerian citizens?",
    "How can someone acquire Nigerian citizenship?",
]

# Create Gradio interface
demo = gr.ChatInterface(
    fn=chat_with_constitution,
    title="🇳🇬 Nigerian Constitution Q&A Chatbot",
    examples=examples
)

# Additional info tab
with demo:
    gr.Markdown("""
    ---
    ### 📚 About This Project
    
    This is a Retrieval-Augmented Generation (RAG) system that allows you to ask questions about the Nigerian Constitution.
    
    **Technical Stack:**
    - **Document Processing:** LangChain PDF Loader + RecursiveCharacterTextSplitter
    - **Embeddings:** sentence-transformers/all-MiniLM-L6-v2
    - **Vector Database:** DataStax AstraDB
    - **LLM:** Gemini-2.5-flash-lite
    - **Framework:** LangChain + Gradio
    
    **Features:**
    - ✅ Semantic search across the entire constitution
    - ✅ Context-aware responses with page citations
    - ✅ Handles complex legal queries
    - ✅ Fast response times (~10-20 seconds)
    
    **Developer:** Namshima Iordye 
    **GitHub:** https://github.com/iordye
    **LinkedIn:** https://www.linkedin.com/in/namshima-iordye-98ba51232
    
    ---
    *Note: This is an AI assistant. For official legal advice, consult a qualified legal professional.*
    """)

# Launch the app
if __name__ == "__main__":
    demo.launch()