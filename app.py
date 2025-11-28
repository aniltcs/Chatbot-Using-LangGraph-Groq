import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing import List, TypedDict

# -----------------------------
# 1. Load API Keys
# -----------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
os.environ['GROQ_API_KEY'] = groq_api_key

# -----------------------------
# 2. Define State
# -----------------------------
class ChatState(TypedDict):
    messages: List[dict]

# -----------------------------
# 3. Create the LLM
# -----------------------------
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# -----------------------------
# 4. Define Node Logic
# -----------------------------
def chatbot_node(state: ChatState):
    conversation = state["messages"]
    response = llm.invoke(conversation)

    conversation.append({"role": "assistant", "content": response.content})
    return {"messages": conversation}

# -----------------------------
# 5. Build the Graph
# -----------------------------
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# -----------------------------
# 6. Compile Graph
# -----------------------------
chatbot_app = graph.compile()

# -----------------------------
# 7. Streamlit UI
# -----------------------------
st.set_page_config(page_title="Groq Chatbot", page_icon="🤖")
st.title("🤖 Chatbot using Groq + LangGraph + Streamlit")

# Initialize Streamlit session state
if "state" not in st.session_state:
    st.session_state.state = {"messages": []}

# Display chat history
for msg in st.session_state.state["messages"]:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        st.chat_message("assistant").write(msg["content"])

# Chat input
user_input = st.chat_input("Type your message...")

if user_input:
    # Add user message
    st.session_state.state["messages"].append(
        {"role": "user", "content": user_input}
    )
    st.chat_message("user").write(user_input)

    # Run through LangGraph
    result = chatbot_app.invoke(st.session_state.state)

    ai_message = result["messages"][-1]["content"]

    # Display assistant response
    st.chat_message("assistant").write(ai_message)

    # Update state
    st.session_state.state = result