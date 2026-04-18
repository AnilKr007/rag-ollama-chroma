import os
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma

from utils import get_text_splitter, get_embedding_model
from config import CHROMA_DB_DIR


def load_documents(data_path="data"):
    docs = []
    for file in os.listdir(data_path):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(data_path, file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = file

            docs.extend(documents)
    return docs


def main():
    print(" Loading documents...")
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    splitter = get_text_splitter()
    split_docs = splitter.split_documents(documents)

    print(f"Split into {len(split_docs)} chunks")

    embedding = get_embedding_model()

    print(" Creating embeddings and storing in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding,
        persist_directory=CHROMA_DB_DIR
    )

    vectorstore.persist()

    print("Ingestion complete!")


if __name__ == "__main__":
    main()