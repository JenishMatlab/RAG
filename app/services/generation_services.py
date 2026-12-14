from retrival import Retriever
from llm import generator
from embed import EmbeddingStore
from reranker import CrossEncoderReranker
from dotenv import load_dotenv
load_dotenv()

def retrieve_chunks(query):
    embedding_store = EmbeddingStore()
    retriever = Retriever(embedding_store.model)
    results=retriever.search(query)
    ce = CrossEncoderReranker()
    results=ce.rerank(query,results)
    content = [item["content"] for item in results]
    return content,results

def generate_answer(query):
    content,result = retrieve_chunks(query)
    generated_answer = generator(content,query)
    metadata = result
    source =[item["source"] for item in metadata]
    chunks_id =[item["chunk_id"] for item in metadata]
    chunks = [item["content"] for item in metadata]
    return generated_answer,source,chunks_id,content
