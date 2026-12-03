import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)


# Load API Key
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")


# Page Configuration
st.set_page_config(
    page_title="Smart PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)


# Application Title
st.title("📚 Smart PDF AI Assistant")
st.write("Upload your PDF and ask questions about it.")


# Check API Key
if not API_KEY:
    st.error("Gemini API Key not found. Check your .env file.")
    st.stop()


# Load Gemini Models
@st.cache_resource
def load_models():

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=API_KEY,
        temperature=0,
        timeout=30
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=API_KEY
    )

    return llm, embeddings


try:
    llm, embeddings = load_models()
    st.success("Gemini API Connected Successfully!")

except Exception as e:
    st.error(f"Model initialization error: {e}")
    st.stop()


# Custom Chain + Runnable Pipeline
def create_custom_chain(retriever, llm):

    prompt = ChatPromptTemplate.from_template("""
You are a helpful PDF Question Answering Assistant.

Answer the user's question using ONLY the information
provided in the PDF context.

Important rules:
1. Read the complete context carefully.
2. Find information related to the question.
3. Do not ignore information just because it is written
   in a different section.
4. If the answer is not present in the context, say:
   This information is not available in the uploaded PDF.
5. Give clear and simple answers.

PDF Context:
{context}

User Question:
{question}

Answer:
""")

    def format_context(data):

        documents = data["context"]

        context_text = "\n\n".join(
            doc.page_content for doc in documents
        )

        return {
            "context": context_text,
            "question": data["question"]
        }

    pipeline = (
        RunnableParallel({
            "context": retriever,
            "question": RunnablePassthrough()
        })
        | RunnableLambda(format_context)
        | prompt
        | llm
        | StrOutputParser()
    )

    return pipeline


# PDF Upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process PDF
if uploaded_file:

    if st.button("Process PDF"):

        try:

            with st.spinner("Processing your PDF..."):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    pdf_path = temp_file.name

                try:

                    # Read PDF
                    loader = PyPDFLoader(pdf_path)
                    documents = loader.load()

                    if not documents:
                        st.error("No PDF pages found.")
                        st.stop()

                    # Split Text
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1200,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(documents)

                    if not chunks:
                        st.error("No readable text found in PDF.")
                        st.stop()

                    # Create Vector Database
                    vector_store = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings
                    )

                    # Create Retriever
                    retriever = vector_store.as_retriever(
                        search_kwargs={"k": 5}
                    )

                    # Create Chain
                    chain = create_custom_chain(
                        retriever,
                        llm
                    )

                    # Save in Session
                    st.session_state.chain = chain
                    st.session_state.retriever = retriever
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.messages = []

                    st.success("PDF processed successfully!")

                    st.write("Total Pages:", len(documents))
                    st.write("Total Chunks:", len(chunks))

                finally:

                    if os.path.exists(pdf_path):
                        os.remove(pdf_path)

        except Exception as e:

            st.error(f"PDF Processing Error: {e}")


# Chat Interface
if "chain" in st.session_state:

    st.divider()

    st.subheader("💬 Chat with PDF")

    st.write("Document:", st.session_state.pdf_name)

    # Display Chat History
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Ask Question
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner("Finding the answer..."):

                    # Retrieve PDF Text
                    retrieved_docs = (
                        st.session_state.retriever.invoke(question)
                    )

                    # Show Retrieved Text
                    with st.expander("View Retrieved PDF Text"):

                        if retrieved_docs:

                            for doc in retrieved_docs:
                                st.write(doc.page_content)

                        else:
                            st.write("No relevant text found.")

                    # Generate Answer
                    answer = st.session_state.chain.invoke(
                        question
                    )

                    st.write(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

            except Exception as e:

                st.error(f"Answer Generation Error: {e}")