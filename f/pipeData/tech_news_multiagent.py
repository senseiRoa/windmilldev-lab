from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from duckduckgo_search import DDGS
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph


class AgentState(TypedDict):
    query: str
    max_results: int
    retries_left: int
    model: str
    ollama_base_url: str
    search_results: list[dict[str, str]]
    search_brief: str
    summary_a: str
    summary_b: str
    final_summary: str
    judge_relevant: bool
    judge_reason: str
    refinement_note: str


def _safe_json_loads(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Extract first JSON object if the model wrapped output in extra text.
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _format_results(results: list[dict[str, str]]) -> str:
    if not results:
        return "No relevant results found."

    lines: list[str] = []
    for i, item in enumerate(results, start=1):
        lines.append(
            f"{i}. Title: {item.get('title', 'N/A')}\n"
            f"   URL: {item.get('url', 'N/A')}\n"
            f"   Source: {item.get('source', 'N/A')}\n"
            f"   Snippet: {item.get('body', 'N/A')}"
        )
    return "\n".join(lines)


def _llm(state: AgentState) -> ChatOllama:
    return ChatOllama(model=state["model"], base_url=state["ollama_base_url"], temperature=0.2)


def search_subagent(state: AgentState) -> AgentState:
    results: list[dict[str, str]] = []
    query = state["query"]

    with DDGS() as ddgs:
        try:
            # Prefer news endpoint for technology-news use cases.
            news = ddgs.news(
                keywords=query,
                region="wt-wt",
                safesearch="moderate",
                max_results=state["max_results"],
            )
            results = list(news)
        except Exception:
            # Fallback to generic web search when news endpoint is unavailable.
            web = ddgs.text(
                keywords=query,
                region="wt-wt",
                safesearch="moderate",
                max_results=state["max_results"],
            )
            results = list(web)

    normalized: list[dict[str, str]] = []
    for r in results:
        normalized.append(
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", r.get("href", ""))),
                "source": str(r.get("source", r.get("provider", ""))),
                "body": str(r.get("body", "")),
            }
        )

    state["search_results"] = normalized
    state["search_brief"] = _format_results(normalized)
    return state


def summarizer_subagent_a(state: AgentState) -> AgentState:
    prompt = (
        "You are summarizer A. Build a concise summary of the most relevant technology news "
        "for the user query. Focus on factual points and trends. Keep it under 140 words.\n\n"
        f"User query: {state['query']}\n\n"
        f"Search data:\n{state['search_brief']}"
    )
    response = _llm(state).invoke(prompt)
    state["summary_a"] = response.content if isinstance(response.content, str) else str(response.content)
    return state


def summarizer_subagent_b(state: AgentState) -> AgentState:
    prompt = (
        "You are summarizer B. Produce a complementary summary from the same sources, "
        "highlighting practical implications and why these news are relevant now. "
        "Keep it under 160 words.\n\n"
        f"User query: {state['query']}\n\n"
        f"Search data:\n{state['search_brief']}"
    )
    response = _llm(state).invoke(prompt)
    state["summary_b"] = response.content if isinstance(response.content, str) else str(response.content)
    return state


def merge_summaries_subagent(state: AgentState) -> AgentState:
    note = state.get("refinement_note", "")
    prompt = (
        "You are the synthesis subagent. Merge summary A and summary B into one coherent answer. "
        "Mention key topics and keep it useful for a user asking for relevant tech news. "
        "Return plain text only, max 220 words.\n\n"
        f"User query: {state['query']}\n"
        f"Refinement note (if any): {note}\n\n"
        f"Summary A:\n{state.get('summary_a', '')}\n\n"
        f"Summary B:\n{state.get('summary_b', '')}"
    )
    response = _llm(state).invoke(prompt)
    state["final_summary"] = response.content if isinstance(response.content, str) else str(response.content)
    return state


def judge_subagent(state: AgentState) -> AgentState:
    prompt = (
        "You are a strict judge agent. Validate whether the answer actually addresses the user request. "
        "Respond as JSON only with keys: relevant (bool), reason (string), missing (string).\n\n"
        f"User query:\n{state['query']}\n\n"
        f"Candidate summary:\n{state.get('final_summary', '')}"
    )
    response = _llm(state).invoke(prompt)
    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = _safe_json_loads(content)

    relevant = bool(parsed.get("relevant", False))
    reason = str(parsed.get("reason", "Judge did not provide reason."))
    missing = str(parsed.get("missing", ""))

    state["judge_relevant"] = relevant
    state["judge_reason"] = reason
    state["refinement_note"] = missing
    return state


def _route_after_judge(state: AgentState) -> str:
    if state.get("judge_relevant", False):
        return "end"

    if state["retries_left"] > 0:
        state["retries_left"] -= 1
        return "retry"

    return "end"


def _build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("search_subagent", search_subagent)
    graph.add_node("summarizer_subagent_a", summarizer_subagent_a)
    graph.add_node("summarizer_subagent_b", summarizer_subagent_b)
    graph.add_node("merge_summaries_subagent", merge_summaries_subagent)
    graph.add_node("judge_subagent", judge_subagent)

    graph.set_entry_point("search_subagent")
    graph.add_edge("search_subagent", "summarizer_subagent_a")
    graph.add_edge("summarizer_subagent_a", "summarizer_subagent_b")
    graph.add_edge("summarizer_subagent_b", "merge_summaries_subagent")
    graph.add_edge("merge_summaries_subagent", "judge_subagent")

    graph.add_conditional_edges(
        "judge_subagent",
        _route_after_judge,
        {
            "retry": "merge_summaries_subagent",
            "end": END,
        },
    )

    return graph.compile()


def main(
    query: str = "noticias de tecnologia mas relevantes de hoy",
    max_results: int = 6,
    retries: int = 1,
    model: str = "llama3.1:8b",
    ollama_base_url: str = "http://plusia-ollama:11434",
) -> dict[str, Any]:
    """
    Multi-agent tech-news pipeline using local Ollama + LangGraph:
    1) Search subagent (DuckDuckGo news)
    2) Two summarizer subagents
    3) Judge subagent for relevance validation
    """

    app = _build_graph()
    final_state = app.invoke(
        {
            "query": query,
            "max_results": max_results,
            "retries_left": retries,
            "model": model,
            "ollama_base_url": ollama_base_url,
            "search_results": [],
            "search_brief": "",
            "summary_a": "",
            "summary_b": "",
            "final_summary": "",
            "judge_relevant": False,
            "judge_reason": "",
            "refinement_note": "",
        }
    )

    return {
        "query": final_state["query"],
        "model": final_state["model"],
        "search_results_count": len(final_state.get("search_results", [])),
        "search_results": final_state.get("search_results", []),
        "summary": final_state.get("final_summary", ""),
        "judge": {
            "relevant": final_state.get("judge_relevant", False),
            "reason": final_state.get("judge_reason", ""),
            "refinement_note": final_state.get("refinement_note", ""),
        },
    }
