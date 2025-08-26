# Document Q&A Chatbot

This is a Streamlit-based chatbot application that allows you to upload PDF or TXT documents and ask questions about their content. The app uses LangChain for retrieval-augmented generation (RAG), HuggingFace for embeddings, FAISS for vector storage, and Groq's Llama3 model for conversational responses.

## Features

- Upload PDF or TXT files
- Ask questions about the uploaded document
- Conversational chat history
- Uses state-of-the-art language and embedding models

## Setup

1. **Clone the repository**  
   ```
   git clone <repo-url>
   cd Langchain Tutorial/RAG-DOC-QA
   ```

2. **Install dependencies**  
  

3. **Set up environment variables**  
   - Create a `.env` file in the project directory.
   - Add your Groq API key:
     ```
     GROQ_API_KEY=your_groq_api_key_here
     ```

## Usage

1. **Run the Streamlit app**  
   ```
   streamlit run app.py
   ```

2. **Upload a document**  
   - Use the file uploader to select a PDF or TXT file.

3. **Ask questions**  
   - Type your question in the input box and view answers along with chat history.

## Dependencies

- [Streamlit](https://streamlit.io/)
- [LangChain](https://python.langchain.com/)
- [HuggingFace Transformers](https://huggingface.co/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Groq API](https://groq.com/)

## Notes

- Uploaded files are saved temporarily for processing.
- Only PDF and TXT files are supported.
- Make sure your Groq API key is valid.

