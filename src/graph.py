"""Self-healing graph: profile -> generate -> execute -> (retry with error | end)."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.nodes import LLM, execute_node, make_generate_node, make_report_node, profile_node
from src.state import AgentState


def route_after_execute(state: AgentState) -> str:
    if state.get("success") or state["attempts"] >= state["max_attempts"]:
        return "report"
    return "generate"


def build_graph(llm: LLM):
    g = StateGraph(AgentState)
    g.add_node("profile", profile_node)
    g.add_node("generate", make_generate_node(llm))
    g.add_node("execute", execute_node)
    g.add_node("report", make_report_node(llm))
    g.add_edge("report", END)
    g.add_edge(START, "profile")
    g.add_edge("profile", "generate")
    g.add_edge("generate", "execute")
    g.add_conditional_edges("execute", route_after_execute, {"generate": "generate", "report": "report"})
    return g.compile()


def run_analysis(llm: LLM, question: str, csv_path: str, output_dir: str,
                 max_attempts: int = 3, table: str | None = None) -> AgentState:
    return build_graph(llm).invoke({
        "question": question, "csv_path": csv_path,
        "output_dir": output_dir, "max_attempts": max_attempts, "table": table,
    })
