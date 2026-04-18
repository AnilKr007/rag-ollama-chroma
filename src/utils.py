from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL


def get_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )


def get_embedding_model():
    return OllamaEmbeddings(model=EMBEDDING_MODEL)