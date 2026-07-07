"""
agent.py — Stateful LangGraph Clinical Router
==============================================
Handles stress-based routing ONLY (tied to /predict).
The RAG Q&A feature is completely separate (see /qa endpoint in main.py).

Graph topology:
    START ──► motivate_node ──► END
"""

import os
import sqlite3
import logging
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)

# ==========================================
# 1. Agent State
# ==========================================
class AgentState(TypedDict):
    messages:     Annotated[list, add_messages]
    stress_score: float
    emotions:     dict
    transcript:   str
    user_name:    str
    user_email:   str
    current_step: str

# ==========================================
# 2. LLM Instance (Gemini)
# ==========================================
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.7,
)

# ==========================================
# 3. Node Functions
# ==========================================
def detects_self_harm(text: str) -> bool:
    phrases = [
        "suicide", "suicidal", 
        "kill myself", "killing myself", "kill me", "killing me",
        "harm myself", "harming myself", "harm me", "harming me",
        "hurt myself", "hurting myself", "hurt me", "hurting me",
        "end my life", "ending my life", "end life", "ending life",
        "cut myself", "cutting myself",
        "hang myself", "hanging myself",
        "overdose", "overdosing",
        "want to die", "wanting to die", "wanna die",
        "better off dead", "don't want to live", "dont want to live",
        "no reason to live", "no point in living"
    ]
    text_lower = text.lower()
    return any(phrase in text_lower for phrase in phrases)



def motivate_node(state: AgentState):
    """Gives a context-aware grounding/supportive response or crisis alert."""
    dominant_emotion = max(state["emotions"], key=state["emotions"].get)
    stress_score = state["stress_score"]
    transcript = state["transcript"]
    user_name = state["user_name"]
    
    # Check for self-harm/crisis in transcript or messages
    last_msg_content = state["messages"][-1].content if state["messages"] else ""
    combined_text = f"{transcript} {last_msg_content}"
    
    if detects_self_harm(combined_text):
        msg = " Your safety is the top priotrty I think You urgently need a psychiatrist. Please call on the given number to book an appointment to any of the nearby psychiatrists."
        return {"messages": [AIMessage(content=msg)], "current_step": "completed"}
        return {"messages": [AIMessage(content=msg)], "current_step": "completed"}
    
    if stress_score >= 0.70:
        stress_level = "Severe"
        guideline = (
            "Acknowledge their severe stress level and emotional state with deep empathy. "
            "Based on the transcript of what they said, give a personalized, supportive 2-3 sentence response "
            "with a detailed clinical grounding exercise (e.g., box breathing, 5-4-3-2-1 technique) to help them calm down immediately."
        )
    elif stress_score >= 0.40:
        stress_level = "Moderate"
        guideline = (
            "Acknowledge their moderate stress level. "
            "Based on the transcript of what they said, give a personalized, supportive 2-3 sentence response "
            "with a brief relaxing grounding exercise."
        )
    else:
        stress_level = "Low"
        guideline = (
            "Acknowledge their low/manageable stress level. "
            "Based on the transcript of what they said, give a warm, supportive 2-3 sentence response "
            "with a simple wellness tip or positive affirmation."
        )

    prompt = (
        f"You are a compassionate wellness assistant. The user '{user_name}' "
        f"just completed a biometric stress assessment. Here is the transcript of what they said: \"{transcript}\"\n\n"
        f"Their calculated stress score is {stress_score:.2f} ({stress_level} stress), "
        f"primarily driven by '{dominant_emotion}' (score: {state['emotions'][dominant_emotion]:.2f}).\n\n"
        f"Instructions:\n"
        f"- {guideline}\n"
        f"- Do NOT suggest booking an appointment, seeing a doctor, or seeing a psychologist/therapist.\n"
        f"- Keep your response short (2-3 sentences)."
    )
    
    response = llm.invoke([SystemMessage(content=prompt)] + list(state["messages"]))
    return {"messages": [response], "current_step": "completed"}


# ==========================================
# 4. Graph Construction & Compilation
# ==========================================
def build_agent(db_path: str):
    """Builds and compiles the LangGraph agent with SQLite-backed persistence."""
    workflow = StateGraph(AgentState)

    workflow.add_node("motivate", motivate_node)

    workflow.add_edge(START, "motivate")
    workflow.add_edge("motivate", END)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    agent = workflow.compile(checkpointer=checkpointer)
    logger.info(f"LangGraph agent compiled with SQLite checkpointer at {db_path}")
    return agent
