import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from pypdf import PdfReader
from config import load_config, get_groq_api
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

load_config()
INDEX_PATH = "../faiss_index"
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)


def groq_llm():
    llm = ChatGroq(groq_api_key=get_groq_api(), model_name='llama-3.1-8b-instant')
    return llm

def huggingface_instruct_embedding():
    return HuggingFaceBgeEmbeddings(
        model_name='BAAI/bge-small-en-v1.5',
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

embedding=huggingface_instruct_embedding()

def get_vector_store(text_chunks):
    if not os.path.exists(INDEX_PATH):
        os.makedirs(INDEX_PATH)
    
    vector_store = FAISS.from_texts(text_chunks, embedding)
    vector_store.save_local(INDEX_PATH)

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. 
    If the answer is not in provided context, say: "Answer is not available in the context".

    Chat history: 
    {chat_history}

    Context:
    {context}

    Question: 
    {question}

    Answer:
    """     
    model = groq_llm()
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question", "chat_history"])
    return prompt | model | StrOutputParser()

def user_input(user_question, chat_history):
    
    if not os.path.exists(INDEX_PATH) or not os.path.exists(f"{INDEX_PATH}/index.faiss"):
        return "Please upload and process a PDF file first to create the knowledge base."

    new_db = FAISS.load_local(INDEX_PATH, embedding, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)
    
    
    context = "\n".join([doc.page_content for doc in docs])
    
    
    formatted_history = ""
    for msg in chat_history:
        role = "Human" if isinstance(msg, HumanMessage) else "AI"
        formatted_history += f"{role}: {msg.content}\n"

    chain = get_conversational_chain()
    
    response = chain.invoke({
        "chat_history": formatted_history,
        "context": context,
        "question": user_question
    })
    
    return response
