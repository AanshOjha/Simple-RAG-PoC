import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# CONFIGURATION - CHAT
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("OPENAI_ENDPOINT")

# Initialize the OpenAI client natively
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

class PurePythonRAG:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.history = [
            {"role": "system", "content": "You are a helpful assistant. Use context to answer."}
        ]
        
    def load_and_chunk(self, text, chunk_size=20):
        # 1. MANUAL CHUNKING: 
        # Hard to maintain. Splitting by words randomly cuts sentences in half, 
        # destroying the semantic meaning needed for good retrieval.
        words = text.split()
        for i in range(0, len(words), chunk_size):
            self.documents.append(" ".join(words[i:i+chunk_size]))
            
        # 2. MANUAL EMBEDDINGS: 
        # Using local HuggingFace embeddings via sentence-transformers
        if self.documents:
            self.embeddings = self.embedder.encode(self.documents)

    def retrieve(self, query, top_k=1):
        # 3. MANUAL RETRIEVAL: 
        # Custom vector math (dot product). This scales terribly. 
        # If you have 1 million documents, computing this in pure Python will freeze your app.
        q_emb = self.embedder.encode([query])[0]
        
        # Calculate similarity score against ALL documents
        similarities = [np.dot(q_emb, doc_emb) for doc_emb in self.embeddings]
        
        # Get indices of highest scores
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.documents[i] for i in top_indices]

    def chat(self, user_message):
        # 4. MANUAL CONTEXT MANAGEMENT:
        # Brittle string joining.
        context = "\n".join(self.retrieve(user_message))
        
        # 5. MANUAL PROMPT MANAGEMENT: 
        # Messy f-strings mixing system instructions, dynamic data, and user input.
        prompt = f"Context:\n{context}\n\nQuestion: {user_message}"
        
        # 6. MANUAL MEMORY MANAGEMENT: 
        # We append the huge prompt to history. 
        self.history.append({"role": "user", "content": prompt})
        
        response = client.chat.completions.create(model=MODEL_NAME, messages=self.history)
        ai_message = response.choices[0].message.content
        
        # 7. HACKY MEMORY FIX:
        # We MUST fix history so the injected context isn't passed along in future turns,
        # otherwise our token count explodes.
        self.history[-1] = {"role": "user", "content": user_message}
        self.history.append({"role": "assistant", "content": ai_message})
        
        return ai_message

if __name__ == "__main__":
    rag = PurePythonRAG()
    
    knowledge_base = (
        "LangChain is a framework for developing applications powered by language models. "
        "It provides abstractions for common tasks like Retrieval-Augmented Generation (RAG), "
        "memory management, and tool calling."
    )
    
    rag.load_and_chunk(knowledge_base)
    
    print("User: What is LangChain?")
    print("AI:", rag.chat("What is LangChain?"))
    
    print("\nUser: What tasks does it help with?")
    print("AI:", rag.chat("What tasks does it help with?"))
