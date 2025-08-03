import os
import json
import random
import numpy as np
import requests
import re
import pymilvus
import pandas as pd
import nltk
import faiss
import pickle
import weaviate
import weaviate.classes as wvcc
import torch
import torch.nn.functional as F
import hashlib

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import HuggingFaceEndpoint
from sentence_transformers import SentenceTransformer
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, list_collections, MilvusClient
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer, AutoModel
from langchain.embeddings.huggingface import HuggingFaceBgeEmbeddings
from typing import List, Dict, Tuple, Optional
from langchain_core.output_parsers import StrOutputParser
from nltk.tokenize import sent_tokenize
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.models import SearchParams
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential
from weaviate.classes.init import Auth
from weaviate.classes.config import Property, DataType
from sklearn.metrics.pairwise import cosine_similarity
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed


filepath='src/config.json'
faiss.omp_set_num_threads(os.cpu_count())

with open(filepath, 'r') as file:
    data = json.load(file)

def initalize_components(dataset):
    global_vars = {}
    for key, value in data[dataset].items():
        global_vars[key] = value  # Dynamically assign to global scope
    return global_vars
    

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
chunk_hash_text_map = {}


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()
    
    

def get_embedding_model(model_name):
    return SentenceTransformer(model_name, device="cpu", cache_folder="/data/cache/sentence_transformers")
  
def get_dimvalue(embedding_model):
    try:
        model = SentenceTransformer(embedding_model)
        dim_value = model.get_sentence_embedding_dimension()
          
    except Exception as e:
        print(f"Error initializing SentenceTransformer model {embedding_model}: {e}")
        # Fallback or raise an error if the model can't be loaded/dimension can't be determined
        if embedding_model == "BAAI/llm-embedder":
          dim_value = 768 # Known dimension for this model
        elif embedding_model == "BAAI/bge-large-zh-v1.5":
          dim_value = 1024 # Known dimension for this model
        else:
          dim_value = 384 # Common default, but might be incorrect
          print(f"Warning: Could not determine exact embedding dimension, using default: {dim_value}")

    return dim_value

def milvus_search(query_embedding, top_k, dataset):
    try:
        connections.connect(alias="default", uri=os.getenv("MILVUS_URI"),
                            token=os.getenv("MILVUS_TOKEN"),
                            secure=True)
        collection = Collection(name=dataset)
        collection.load()

        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["text"]
        )

        return [hit.entity.get("text") for hits in results for hit in hits]
    except Exception as e:
        print(f"Milvus error: {e}")
        return []

# Assume FAISS index and associated texts are loaded from disk
_index_cache = {}
def load_faiss_index(index_path, data_path):
    if index_path in _index_cache:
        return _index_cache[index_path]
    if not os.path.exists(index_path) or not os.path.exists(data_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(data_path, "rb") as f:
        metadata = pickle.load(f)

    _index_cache[index_path] = (index, metadata)
    return index, metadata

def faiss_search(query_embedding, top_k, dataset):
    datasetid = dataset
    index_path = f"src/collections/"+datasetid+"/index.faiss"
    data_path = f"src/collections/"+datasetid+"/metadata.pkl"
    index, texts = load_faiss_index(index_path, data_path)
    if index is None or texts is None:
        return []

    query_np = np.array([query_embedding]).astype("float32")
    D, I = index.search(query_np, top_k)

    # The loaded 'texts' object is a dictionary with keys 'field_schema', 'vectors', and 'docs'.
    # We need to access the list of documents under the 'docs' key.
    if isinstance(texts, dict) and "docs" in texts:
        docs_list = texts["docs"]
        # Ensure indices are within the bounds of the 'docs_list'
        valid_indices = [i for i in I[0] if i < len(docs_list)]
        # Return the 'text' content from the dictionaries in the 'docs_list'
        return [docs_list[i].get("text") for i in valid_indices]
    else:
        print("Error: Expected 'docs' key not found in loaded metadata or texts is not a dictionary.")
        return []

def qdrant_search(query_embedding, top_k, dataset):
    try:
        client = QdrantClient(
            url=os.getenv("QUADRANT_HOST"),
            api_key=os.getenv("QUADRANT_API_KEY")
        )

        collection_name = dataset

        results = client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True,
            search_params=SearchParams(hnsw_ef=128)  # Optional tuning param
        )

        return [point.payload.get("text") for point in results]
        # return ["error", "error2"]

    except Exception as e:
        print(f"Qdrant error: {e}")
        return [e]

def weaviate_search(query_embedding, top_k, dataset):
    try:
        client = weaviate.connect_to_weaviate_cloud(cluster_url=os.getenv("WEAVIATE_URL"), auth_credentials=Auth.api_key(os.getenv("WEAVIATE_API_KEY")))
        collection = dataset
        results = collection.query.near_vector(query_embedding, limit=top_k)
        return [obj.properties.get("text") for obj in results.objects]
    except Exception as e:
        print(f"Weaviate error: {e}")
        return []

@lru_cache(maxsize=1024)
def cached_embedding(query, model_name):
    model = get_embedding_model(model_name)
    return tuple(model.encode(query).tolist())  # convert to tuple for hashability    

def retrieve_documents(query, dataset, embedding_model, backend, top_k=5):

    model = get_embedding_model(embedding_model)

    try:
        query_embedding = list(cached_embedding(query, embedding_model))
    except Exception as e:
        print(f"Error encoding query: {e}")
        return ["error", "error2", "error3"]

    if backend == "milvus":
        return milvus_search(query_embedding, top_k, dataset)
    elif backend == "faiss":
        return faiss_search(query_embedding, top_k, dataset)
    elif backend == "qdrant":
        return qdrant_search(query_embedding, top_k, dataset)
    elif backend == "weaviate":
        return weaviate_search(query_embedding, top_k, dataset)
    else:
        return ["Inside"]

@lru_cache
def cached_rerank(query: str, documents: Tuple[str], rerankmodel: str):
    reranker = CrossEncoder(rerankmodel)
    query_doc_pairs = [(query, doc) for doc in documents]
    def score_pair(pair):
        return reranker.predict([pair])[0]    
    with ThreadPoolExecutor(max_workers=8) as executor:
        scores = list(executor.map(score_pair, query_doc_pairs))
    return tuple(scores)
    

# Global cache
rerank_cache = {}

def hash_rerank_inputs(query: str, documents: List[str], model: str) -> str:
    """
    Generates a unique hash key based on query, documents, and model.
    """
    combined = query + "||" + model + "||" + "||".join(documents)
    return hashlib.md5(combined.encode('utf-8')).hexdigest()

def rerank_documents(query, documents, embeddingmodel, rerankmodel):
    if not documents:
        return [], []

    # Generate a unique cache key
    cache_key = hash_rerank_inputs(query, documents, rerankmodel)

    # Return from cache if available
    if cache_key in rerank_cache:
        return rerank_cache[cache_key]

    try:
        reranker = CrossEncoder(rerankmodel)
    except Exception as e:
        print(f"Error loading reranking model: {e}")
        return documents, [-1.0] * len(documents)

    # Create query-document pairs
    query_doc_pairs = [(query, doc) for doc in documents]

    try:
        scores = reranker.predict(query_doc_pairs)
    except Exception as e:
        print(f"Error during reranking prediction: {e}")
        return documents, [-1.0] * len(documents)

    # Pair documents with scores and sort them
    scored_documents = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

    sorted_docs = [doc for doc, score in scored_documents]
    sorted_scores = [score for doc, score in scored_documents]

    # Cache the result
    rerank_cache[cache_key] = (sorted_docs, sorted_scores)

    return sorted_docs, sorted_scores

def repack_documents(documents, scores, strategy="forward", top_k=None):
    strategy = strategy
    scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
    
    if top_k:
        scored_docs = scored_docs[:top_k]
    ordered_docs = [] # Initialize ordered_docs here

    # Forward: highest to lowest score
    if strategy == "forward":
        ordered_docs = [doc for _, doc in scored_docs]

    # Reverse: lowest to highest score
    elif strategy == "reverse":
        ordered_docs = [doc for _, doc in scored_docs[::-1]]

    # Sides: center-focused packing (alternate top-down into center)
    elif strategy == "sides":
        left = 0
        right = len(scored_docs) - 1
        turn = True  # Alternate from top, bottom
        while left <= right:
            if turn:
                ordered_docs.append(scored_docs[left][1])
                left += 1
            else:
                ordered_docs.append(scored_docs[right][1])
                right -= 1
            turn = not turn

    return ordered_docs
    
@lru_cache
def cached_compress(context: str, model_name: str, max_len: int, min_len: int):
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    compressor = pipeline("summarization", model=model, tokenizer=tokenizer)
    compressed = compressor(context, max_length=max_len, min_length=min_len, do_sample=False)
    return compressed[0]['summary_text']
    
# Simple hash-based cache key for variable-length chunk texts
def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

# Cache summarization results for each chunk
@lru_cache(maxsize=128)
def cached_summarize_chunk(chunk_hash_key: str, model_name: str):
    summarizer = pipeline("summarization", model=model_name, tokenizer=model_name)
    return summarizer(chunk_hash_text_map[chunk_hash_key], max_length=300, min_length=100, do_sample=False)[0]["summary_text"]

def chunked_summarize(documents, model, tokenizer, chunk_size=1000, max_workers=4):
    # Step 1: Chunk the documents
    chunks = []
    current = ""
    for doc in documents:
        if len(current) + len(doc) > chunk_size:
            chunks.append(current.strip())
            current = doc
        else:
            current += " " + doc
    if current:
        chunks.append(current)

    # Step 2: Prepare model identifier string
    model_name = model.name_or_path if hasattr(model, 'name_or_path') else str(model)

    # Step 3: Define thread-safe summarization function
    def summarize_chunk(chunk):
        key = chunk_hash(chunk)
        return cached_summarize_chunk(key, chunk, model_name)

    # Step 4: Run summarization in parallel
    summaries = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(summarize_chunk, chunk): chunk for chunk in chunks}
        for future in as_completed(futures):
            try:
                summaries.append(future.result())
            except Exception as e:
                print(f"Summarization error: {e}")
                summaries.append("")

    return " ".join(summaries)   

def compress_documents(documents, max_len, min_len, model_name):
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return chunked_summarize(documents, model, tokenizer, chunk_size=1000)  

def compress_documents_fiass(documents, max_length, min_length, summarization_model):
    model = AutoModelForSeq2SeqLM.from_pretrained(summarization_model)
    tokenizer = AutoTokenizer.from_pretrained(summarization_model)
    compressor = pipeline("summarization", model=model, tokenizer=tokenizer)
    combined_text = " ".join(documents)
    compressed = compressor(combined_text, max_length=max_length, min_length=min_length, do_sample=False) #500, 100
    return compressed[0]['summary_text']

def generate_rag_response(context: str, question: str, template: str, generator_model: str, temperature: float, max_tokens:Optional[int] = 512) -> str:

    if template=="no_context_template":
        final_template = """Question: {question}
                            Helpful Answer:"""
    elif template=="short_context_template":
        final_template = """Answer the question using the provided context.
                            Context: {context}
                            Question: {question}
                            Helpful Answer:"""
    elif template=="long_context_template":
        final_template = """You are a chatbot providing answers to user queries. You will be given one or more context documeUse the information in the documents to answer the question. \
                            If the documents do not provide enough information for you to answer the question, then say \
                            "The documents are missing some of the information required to answer the question." Don’t quotenot in the documents. Don’t try to make up an answer.
                            Context Documents:{context}
                            Question: {question}
                            Helpful Answer:"""
    elif template=="long_CoT_context_template":
        final_template= """You are a chatbot providing answers to user queries. You will be given one or more context documeUse the information in the documents to answer the question.
            If the documents do not provide enough information for you to answer the question, then say \
            "The documents are missing some of the information required to answer the question." Don’t quotenot in the documents. Don’t try to make up an answer.
            Think step by step and explain your reasoning, quoting the documents when necessary.
            Context Documents:{context}
            Question: {question}
            Helpful Answer:"""

    # Get the API key from the environment variable
    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY environment variable not found. Please set it.")

    # Initialize the Groq client
    client = Groq(api_key=groq_api_key.strip())

    formatted_prompt = final_template.format(context=context, question=question)

    try:
        # Call the Groq API for chat completions
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": formatted_prompt,
                }
            ],
            model=generator_model, # Using the model specified in your example
            temperature=temperature, # Aligning with previous temperature setting
            max_tokens=max_tokens,  # Aligning with previous max_new_tokens setting
        )

        # Extract the generated content
        response_content = chat_completion.choices[0].message.content
        return response_content
    except Exception as e:
        print(f"An error occurred while calling Groq API: {e}")
        return "Error: Could not generate response." 

def run_rag(query_asked, input_dataset):
    global_vars = initalize_components(input_dataset)
    generator_model = global_vars["generator_model"]
    temperature = global_vars["temperature"]
    max_tokens = global_vars["max_tokens"]
    template = global_vars["template"]
    summarization_model = global_vars["summarization_model"]
    embedding_model = global_vars["embedding_model"]
    reranking_model = global_vars["reranking_model"]
    strategy = global_vars["repacking_strategy"]
    vector_db = global_vars["vector_db"]
    #print("Starting retrived docs")
    retrieved_docs = retrieve_documents(query_asked, input_dataset, embedding_model, vector_db)
    #retrieved_docs = retrieve_documents("What if I fail to latch the tailgate properly?", "delucionqa", "BAAI/llm-embedder", "faiss")
    #print(retrieved_docs)
    print("Starting reranking")
    if len(retrieved_docs) > 0:
        try:
            # Try cached + threaded reranking first
            documents_tuple = tuple(retrieved_docs)
            scores = list(cached_rerank(query_asked, documents_tuple, reranking_model))
            # Pair and sort
            scored_documents = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
            documents = [doc for doc, _ in scored_documents]
            scores = [score for _, score in scored_documents]
        except Exception as e:
            print(f"Fallback to regular reranker due to error: {e}")
            documents, scores = rerank_documents(query_asked, retrieved_docs, embedding_model, reranking_model)
        repacked_docs = repack_documents(documents, scores, strategy)
        context = compress_documents_fiass(repacked_docs,500,100,summarization_model) if vector_db == "faiss" else compress_documents(repacked_docs,500,100,summarization_model)
        response = generate_rag_response(context, query_asked, template, generator_model, temperature, max_tokens)
    else:
        response = "No documents retrived!!"
    
    return response.replace("<think>", "").replace("</think>", "")
    # return context