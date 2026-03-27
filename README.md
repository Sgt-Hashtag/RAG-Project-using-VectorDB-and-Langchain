# RAG Project with ObjectBox and LangChain
 - This is a RAG Project using ObjectBox VectorDB and LangChain. RAG is used to augment a language model's knowledge base actively, ensuring your AI can access and reason with your data. FAISS or ObjectBox can be used here, without the data ever needing to leave the device.

![Streamlit Web App Interface](./images/rag_demo.gif)


## Description
- This project showcase an advanced RAG system that uses Objectbox vectorDB and Groq's LLAM3 model to retrieve embedded information from different PDF documents.

Steps followed here:
- PyPdfDirectoryLoader` document loader to load the PDF documents from the `us-census-data` directory.
- Transformed each text into a chunk of `1000` using the `RecursiveCharacterTextSplitter` using langchain
- stored the vector embeddings in the OB vectorDB generated using`HuggingFaceBgeEmbeddings`
- setup the llm `ChatGroq` with the `llama-3.1-8b-instant` model.
- Setup `ChatPromptTemplate`
- Created the `document_chain` and `retrieval_chain` for chaining llm to prompt and `retriever` to `document_chain` respectively

## Libraries Used
 - langchain==0.1.20
 - langchain-community==0.0.38
 - langchain-core==0.1.52
 - langchain-groq==0.1.3
 - langchain-objectbox
 - python-dotenv==1.0.1
 - pypdf==4.2.0

## Installation
 - Clone the Repository:
 - Create and Activate Virtual Environment (Recommended)
    - `conda create -n rag_demo python==3.12`
    - `conda activate rag_demo`
 - Navigate to the projects directory `cd ./End-to-End-RAG-Project-using-ObjectBox-and-LangChain` using your terminal
 - Install Libraries: `pip install -r requirements.txt`
 - create a .env file same as the file example provided and add your tokens here
 - Navigate to the app directory `cd ./app` using your terminal 
 - run `streamlit run app.py`
 - open the link displayed in the terminal on your preferred browser
 - Click on the `Embedd Documents` button if its asked and wait until the documnets are processed 
 - Then click 'R' and the rerun loads your query window
 - Enter your question from the PDFs found in the `us-census-data` directory

