"""Self-healing graph: profile -> generate -> execute -> validate -> report, retrying on error or rejection."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.nodes import (LLM, execute_node, make_generate_node, make_validate_node,
                       profile_node, report_node)
from src.state import AgentState


def _exhausted(state: AgentState) -> bool:
    return state["attempts"] >= state["max_attempts"]


def route_after_execute(state: AgentState) -> str:
    if state.get("success"):
        return "validate"
    return "report" if _exhausted(state) else "generate"


def route_after_validate(state: AgentState) -> str:
    return "report" if state.get("validated") or _exhausted(state) else "generate"


def build_graph(llm: LLM, validate: bool = True, max_rejections: int = 0):
    g = StateGraph(AgentState)
    g.add_node("profile", profile_node)
    g.add_node("generate", make_generate_node(llm))
    g.add_node("execute", execute_node)
    g.add_node("validate", make_validate_node(llm, validate, max_rejections=max_rejections))
    g.add_node("report", report_node)
    g.add_edge(START, "profile")
    g.add_edge("profile", "generate")
    g.add_edge("generate", "execute")
    g.add_conditional_edges("execute", route_after_execute,
                            {"validate": "validate", "generate": "generate", "report": "report"})
    g.add_conditional_edges("validate", route_after_validate, {"generate": "generate", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


def run_analysis(llm: LLM, question: str, csv_path: str, output_dir: str,
                 max_attempts: int = 3, table: str | None = None, validate: bool = True,
                 template_title: str | None = None, lang: str = "tr",
                 max_rejections: int = 0) -> AgentState:
    return build_graph(llm, validate, max_rejections).invoke({
        "question": question, "csv_path": csv_path, "output_dir": output_dir,
        "max_attempts": max_attempts, "table": table,
        "template_title": template_title, "lang": lang,
    })
