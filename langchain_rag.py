# To run this, you need: pip install langchain langchain-openai faiss-cpu
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

class LangChainRAG:
    def __init__(self):
        # Load custom configuration from environment variables
        api_key = os.getenv("API_KEY")
        base_url = os.getenv("OPENAI_ENDPOINT")
        model_name = os.getenv("MODEL_NAME", "gpt-3.5-turbo")

        # Standardized model interfaces. Swapping to Anthropic is just changing this line.
        self.llm = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.history = ChatMessageHistory()
        
    def load_and_chunk(self, text):
        # 1. SMART TEXT SPLITTER: 
        # Keeps paragraphs and sentences intact rather than arbitrarily chopping words.
        splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
        docs = splitter.create_documents([text])
        
        # 2 & 3. AUTOMATED EMBEDDING & VECTOR STORE: 
        # FAISS is a highly optimized C++ vector DB. Handles millions of vectors instantly.
        self.vectorstore = FAISS.from_documents(docs, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 1})
        
        self._setup_chain()

    def _setup_chain(self):
        # 4 & 5. PROMPT TEMPLATES & CONTEXT MANAGEMENT: 
        # Clean, declarative, reusable. No messy f-strings.
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use context to answer.\n\nContext:\n{context}"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}")
        ])
        
        # Build the DAG (Directed Acyclic Graph)
        # This tells LangChain exactly how data should flow.
        doc_chain = create_stuff_documents_chain(self.llm, prompt)
        retrieval_chain = create_retrieval_chain(self.retriever, doc_chain)
        
        # 6. AUTOMATIC MEMORY MANAGEMENT:
        # LangChain automatically fetches history before the LLM call,
        # and cleanly updates history afterwards without context bloat.
        self.chat_chain = RunnableWithMessageHistory(
            retrieval_chain,
            lambda session_id: self.history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

    def chat(self, user_message):
        # Invoke handles retrieval, prompt injection, LLM calling, and memory updating implicitly.
        response = self.chat_chain.invoke(
            {"input": user_message},
            config={"configurable": {"session_id": "default"}}
        )
        return response["answer"]

if __name__ == "__main__":
    rag = LangChainRAG()
    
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
