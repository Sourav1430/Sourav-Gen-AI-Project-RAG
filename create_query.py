import chromadb
from dotenv import load_dotenv
import os
load_dotenv()
from pprint import pprint
import streamlit as st
import time

def Retrieve_PersistentClient_local_DB():
    #Retrieve PersistentClient local DB
    client = chromadb.PersistentClient(path="./DB")
    collection = client.get_or_create_collection(name="Ascension_DB")
    print("#Retrieve PersistentClient local DB")
    return collection

def EmbeddingFunction(YOUR_API_KEY):
    #EmbeddingFunction
    # YOUR_API_KEY = os.getenv("GOOGLE_AI_STUDIO")
    os.environ["GOOGLE_API_KEY"] = YOUR_API_KEY
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    print("#EmbeddingFunction")
    return embeddings

def Retrieve_from_Chroma_DB_Locally(embeddings, question):
    #Retrieve from Chroma DB Locally
    from langchain_chroma import Chroma
    vector_store = Chroma(
        collection_name="Ascension_DB",
        embedding_function=embeddings,
        persist_directory="./DB")
    # results = vector_store.similarity_search_by_vector(embedding=embeddings.embed_query(question), k=2)
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    results = retriever.invoke(question)
    pprint("#Retrieve from Chroma DB Locally")
    return results

def Invoke_Chain(question, results):
    #Invoke Chain
    from langchain_google_genai import GoogleGenerativeAI   
    llm = GoogleGenerativeAI(model="gemini-2.5-pro")
    output = llm.invoke(f"Based on the following content, answer the user's question concisely. Provide only the answer, nothing else. Question: {question} Content: {results}")
    print(output)
    return output


st.header('Welcome To Ascension 🏩 RAG Chatbot') 

if 'user_input' not in st.session_state:
    st.session_state.user_input = None
if 'output' not in st.session_state:
    st.session_state.output = None

YOUR_API_KEY = st.text_input('Please enter your API key: ', type="password")
question = st.text_input('Please ask your question based on your document: ', key='user_input')
placeholder = st.empty()
def processing():
    with placeholder.container():
        with st.spinner("processing the data...", show_time=True):
            Retrieve_PersistentClient_local_DB()
            embeddings = EmbeddingFunction(YOUR_API_KEY)
            question = st.session_state.user_input
            results = Retrieve_from_Chroma_DB_Locally(embeddings, question)
            st.session_state.output = Invoke_Chain(question, results)
            st.session_state.output = st.session_state.output
            st.session_state.clear_input = True
    
button = st.button('Submit', on_click=processing)
if button and st.session_state.output:
    st.success('Please find the answer below: ')
    st.write(st.session_state.output)
