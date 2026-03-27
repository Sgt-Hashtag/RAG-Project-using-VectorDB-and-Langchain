import time
import streamlit as st
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_objectbox.vectorstores import ObjectBox
from langchain_core.prompts import ChatPromptTemplate
from utils import groq_llm, huggingface_instruct_embedding

# --- Configuration ---
DB_PATH = "../objectbox"

# Initialize Session State
if "vectors" not in st.session_state:
    st.session_state.vectors = None

st.set_page_config(layout='wide', page_title="RAG Demonstration")
st.title('RAG Pipeline Demo - VectorstoreDB with LLAMA3')

# --- Prompt Setup ---
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Questions: {input}
    """
)

# --- Functions ---

@st.cache_resource
def get_embeddings():
    """Caches the embedding model to ensure consistency between indexing and querying."""
    return huggingface_instruct_embedding()

def vector_embedding():
    embeddings = get_embeddings()
    
    # Dynamically get dimensions from the model
    test_vec = embeddings.embed_query("test")
    dims = len(test_vec)
    
    # Load and Split
    loader = PyPDFDirectoryLoader('../us-census-data')
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_docs = splitter.split_documents(docs[:200])

    # Initialize Vectorstore
    st.session_state.vectors = ObjectBox.from_documents(
        final_docs,
        embeddings,
        embedding_dimensions=dims,
        db_directory=DB_PATH
    )
    st.success(f"ObjectBox Database is ready with {len(final_docs)} chunks.")

# --- UI Logic ---

# Hide the button if documents are already embedded to keep the UI clean
if st.session_state.vectors is None:
    if st.button('Embed Documents'):
        with st.spinner("Chunking and Embedding documents..."):
            vector_embedding()
else:
    # This section only shows once embeddings are ready
    st.info("Documents are embedded and ready for questions.")
    
    user_input = st.text_input('Enter your question from documents')

    if user_input:
        # Define retriever with specific search parameters
        retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 5})
        
        # Pre-fetch docs for the UI preview
        retrieved_docs = retriever.get_relevant_documents(user_input)
        
        if not retrieved_docs:
            st.warning("No relevant context found in the documents for this query.")
        else:
            st.write(f"Retrieved docs: {len(retrieved_docs)}")
            
            # Setup Chains
            document_chain = create_stuff_documents_chain(groq_llm(), prompt)
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            # Invoke Chain
            start_time = time.process_time()
            response = retrieval_chain.invoke({'input': user_input})
            elapsed_time = time.process_time() - start_time

            # Display Results
            st.subheader("Answer")
            st.write(response['answer'])
            st.caption(f"Response time: {elapsed_time:.2f} secs")

            with st.expander("Document Similarity Search (Context)"):
                for i, doc in enumerate(response["context"]):
                    st.markdown(f"**Chunk {i+1}**")
                    st.write(doc.page_content)
                    st.divider()

    # Optional: Add a button to reset the state if you want to re-embed
    if st.button("Reset Database"):
        st.session_state.vectors = None
        st.rerun()
