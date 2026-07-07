"""
chatbot.py — 100% Local Conversational RAG with Persistent Memory
========================================================================
Runs entirely on your machine using Ollama (llama3.2:1b for chat, mxbai for search).
"""

import os
import sqlite3
from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict, Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# 1. Setup Local Models & Database
# ==========================================
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.7,
)
print("Loading Clinical Database...")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
embeddings = OllamaEmbeddings(model="mxbai-embed-large:latest", base_url=OLLAMA_HOST)

# Load the FAISS index built by ingest.py
vector_store = FAISS.load_local(
    "./models/vector_store", 
    embeddings, 
    allow_dangerous_deserialization=True
)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# ==========================================
# 2. Define the Chat State
# ==========================================
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    context: str

# ==========================================
# 3. Define Nodes
# ==========================================
def retrieve_node(state: ChatState):
    """Searches the FAISS database based on the user's latest message."""
    user_message = state["messages"][-1].content
    docs = retriever.invoke(user_message)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context}

def generate_node(state: ChatState):
    """Passes the chat history and retrieved clinical context to Gemma."""
    system_prompt = f"""You are a highly empathetic, conversational AI mental health companion.
    Use the following clinical context to guide the user, offer coping strategies, and validate their feelings.
    Keep the conversation fluid, natural, and warm. Do not sound like a robot reading a textbook.
    
    Clinical Context:
    {state['context']}
    """
    
    messages_to_send = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages_to_send)
    return {"messages": [response]}

# ==========================================
# 4. Build Graph with Persistent Memory
# ==========================================
workflow = StateGraph(ChatState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Create a local SQLite database file to store all conversations permanently
os.makedirs("models", exist_ok=True)
db_path = os.path.join("models", "chat_threads.db")
conn = sqlite3.connect(db_path, check_same_thread=False)
memory = SqliteSaver(conn)

# Compile the graph
chatbot_app = workflow.compile(checkpointer=memory)

# ==========================================
# 5. Terminal Execution Loop
# ==========================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("AI Mental Health Companion Started (100% Local)")
    print("Type 'quit' or 'exit' to stop.")
    print("="*50)
    
    user_email = input("Enter your email (used as your unique session ID): ").strip()
    config = {"configurable": {"thread_id": user_email}}
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            print("Session ended. Take care.")
            break
            
        initial_state = {"messages": [HumanMessage(content=user_input)]}
        
        response = chatbot_app.invoke(initial_state, config=config)
        ai_reply = response["messages"][-1].content
        
        print(f"\nAI: {ai_reply}")
