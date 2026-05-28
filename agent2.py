from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from typing import TypedDict, List
import os

os.environ["GROQ_API_KEY"] = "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"

# ── State ─────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: List[HumanMessage | AIMessage]
    question: str
    answer: str
    needs_search: bool

# ── LLM ──────────────────────────────────────────────────
llm = ChatGroq(model="llama-3.3-70b-versatile")

# ── Node 1: Router ────────────────────────────────────────
def router(state: AgentState) -> AgentState:
    question = state["question"]
    prompt = f"""Does this question require current/realtime information to answer?
    Question: {question}
    Reply with only YES or NO."""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    needs_search = "YES" in response.content.upper()
    state["needs_search"] = needs_search
    return state

# ── Node 2: Think ─────────────────────────────────────────
def think(state: AgentState) -> AgentState:
    question = state["question"]
    
    if state["needs_search"]:
        # In real agent this would call a search tool
        # For now we tell LLM it needs to search
        prompt = f"Answer this question using your best knowledge (note: realtime search not available): {question}"
    else:
        prompt = question
    
    response = llm.invoke([HumanMessage(content=prompt)])
    state["answer"] = response.content
    state["messages"].append(AIMessage(content=response.content))
    return state

# ── Routing function ──────────────────────────────────────
def should_search(state: AgentState) -> str:
    if state["needs_search"]:
        return "needs_search"
    return "no_search"

# ── Graph ─────────────────────────────────────────────────
graph = StateGraph(AgentState)

graph.add_node("router", router)
graph.add_node("think", think)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    should_search,
    {
        "needs_search": "think",
        "no_search": "think"
    }
)

graph.add_edge("think", END)

app = graph.compile()

# ── Run ───────────────────────────────────────────────────
if __name__ == "__main__":
    question = input("Ask anything: ")
    result = app.invoke({
        "messages": [HumanMessage(content=question)],
        "question": question,
        "answer": "",
        "needs_search": False
    })
    print(f"\nNeeds search: {result['needs_search']}")
    print(f"\nAnswer: {result['answer']}")