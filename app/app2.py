import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from utils import get_pdf_text, get_text_chunks, get_vector_store, user_input


st.set_page_config(page_title="PDF Chat", layout="centered")
st.title("Chat with multiple PDFs")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.title("Document Menu")
    pdf_docs = st.file_uploader("Upload your PDF Files", type="pdf", accept_multiple_files=True)
    
    if st.button("Process Documents"):
        if pdf_docs:
           
            with st.status("Analyzing Documents...", expanded=True) as status:
                st.write("Extracting text from PDFs...")
                raw_text = get_pdf_text(pdf_docs)
                
                st.write("Splitting text into manageable chunks...")
                text_chunks = get_text_chunks(raw_text)
                
                st.write("Building vector search index...")
                get_vector_store(text_chunks)
                
                status.update(label="Index Ready!", state="complete", expanded=False)
            
            st.success("You can now start chatting!")
            st.rerun() 
        else:
            st.warning("Please upload files first.")

chat_container = st.container()
with chat_container:
    for message in st.session_state.chat_history:
        if isinstance(message, AIMessage):
            with st.chat_message('assistant'):
                st.markdown(message.content)
        elif isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)

user_question = st.chat_input("Ask a question about your documents...")

if user_question:
    st.session_state.chat_history.append(HumanMessage(content=user_question))
    with st.chat_message("user"):
        st.markdown(user_question)
        
    with st.chat_message("assistant"):
        with st.spinner("Searching through documents..."):
            response = user_input(user_question, st.session_state.chat_history)
            st.markdown(response)
    
    st.session_state.chat_history.append(AIMessage(content=response))