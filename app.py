import streamlit as st
import os
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Streamlit App Title
st.title(" Document Q&A Chatbot")


# Chat history initialization
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # [(role, message), ...]

# Upload document
uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

if uploaded_file:
    # Save temporarily
    file_path = f"./temp_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    # Load document
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)

    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Create embeddings + vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Define retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Define LLM (Groq chat model)
    llm = ChatGroq(
        model="llama3-8b-8192",  # conversational model
        api_key=groq_api_key
        
    )

    # Prompt with chat history
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the provided context + conversation history to answer briefly"),
        ("user", "Chat history: {history}\n\nContext: {context}\n\nQuestion: {question}")
    ])

    # QnA function
    def answer_question(question):
        docs = retriever.get_relevant_documents(question)
        context = "\n".join([d.page_content for d in docs])

        # Format history for the prompt
        history_text = "\n".join([f"{role}: {msg}" for role, msg in st.session_state.chat_history])

        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"history": history_text, "context": context, "question": question})

    # User input
    user_q = st.text_input("Ask a question about the document:")

    if user_q:
        response = answer_question(user_q)

        # Save to history
        st.session_state.chat_history.append(("user", user_q))
        st.session_state.chat_history.append(("assistant", response))

    # Display chat history
    if st.session_state.chat_history:
        st.subheader("Chat History")
        for role, msg in st.session_state.chat_history:
            st.markdown(f"**{role.capitalize()}:** {msg}")
