from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from utils import get_embedding_model
from config import CHROMA_DB_DIR, LLM_MODEL, TOP_K


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    print(" Loading vector DB...")

    embedding = get_embedding_model()

    vectorstore = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embedding
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    llm = Ollama(model=LLM_MODEL)

    # Prompt template
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {question}
    """)

    # RAG Chain (modern)
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    while True:
        query = input("\n Ask a question (or 'exit'): ")

        if query.lower() == "exit":
            break

        response = rag_chain.invoke(query)

        print("\n Answer:")
        print(response)


if __name__ == "__main__":
    main()