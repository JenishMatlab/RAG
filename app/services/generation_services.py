from retrival import Retriever
from llm import generator
from embed import EmbeddingStore

def retrieve_chunks(query):
    embedding_store = EmbeddingStore()
    retriever = Retriever(embedding_store.model)
    results=retriever.search(query)
    content = [item["content"] for item in results]
    return content,results

def generate_answer(query):
    content = retrieve_chunks(query)[0]
    generated_answer = generator(content,query)
    return generated_answer
