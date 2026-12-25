"""Streamlit app for asking questions about your own documents."""
import os

import streamlit as st
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI

from indexer import get_embeddings, get_index, list_documents


def answer(path, question):
    llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash"))
    store = get_index(path, get_embeddings())
    chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=store.as_retriever())
    return chain.invoke({"query": question})["result"]


def main():
    st.title("Chat with Your Documents")

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Set GOOGLE_API_KEY in your .env file, then restart the app.")
        return

    documents = list_documents()
    if not documents:
        st.info("Add PDF or TXT files to the doc folder, then refresh this page.")
        return

    selected = st.selectbox("Document", documents, format_func=lambda path: path.name)
    question = st.text_input("Ask a question")
    if question:
        try:
            with st.spinner("Reading the document..."):
                st.write(answer(selected, question))
        except Exception as error:
            st.error(f"Could not answer the question: {error}")


if __name__ == "__main__":
    main()
