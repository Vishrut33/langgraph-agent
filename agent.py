from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from typing import TypedDict, List
import os

os.environ["GROQ_API_KEY"] = "your-groq-api-key"

class AgentState(TypedDict):
    messages: List[HumanMessage | AIMessage]
    next_step:str

llm = ChatGroq(model="llama-3.3-70b-versatile")

def think(state: AgentState) -> AgentState:
    messages = state["messages"]
    response = llm.invoke(messages)
    state["messages"].append(AIMessage(content=response.content))
    state["next_step"] = "end"
    return state

def should_continue(state: AgentState) -> str:
    return state["next_step"]

from langgraph.graph import StateGraph, END
graph = StateGraph(AgentState)
graph.add_node("think", think)
graph.set_entry_point("think")
graph.add_conditional_edges(
    "think",
    should_continue,
    {"end": END}
)

app = graph.compile()

if __name__ == "__main__":
    question = input("Ask anything: ")
    result = app.invoke({
        "messages": [HumanMessage(content=question)],
        "next_step": "think"
    })
    print("\n Answer:", result["messages"][-1].content)