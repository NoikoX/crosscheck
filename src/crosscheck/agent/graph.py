"""The agent as a LangGraph state machine.

    START -> plan -> retrieve -> grade --(gap found, hops left)--> retrieve
                                   \\--(enough, or out of hops)--> extract -> answer -> END

LangGraph runs the nodes, passes the state between them and follows the
conditional edge; the nodes themselves are plain functions in nodes.py.
"""

import time
from collections.abc import Iterator
from functools import partial

from langgraph.graph import END, START, StateGraph

from crosscheck.agent.nodes import (
    Deps,
    answer_node,
    extract_node,
    grade_node,
    plan_node,
    retrieve_node,
    route_after_grade,
)
from crosscheck.agent.state import AgentState
from crosscheck.rag.baseline import elapsed_ms
from crosscheck.rag.schemas import RAGAnswer, Step, final_answer


def build_graph(deps: Deps):
    graph = StateGraph(AgentState)
    graph.add_node("plan", partial(plan_node, deps=deps))
    graph.add_node("retrieve", partial(retrieve_node, deps=deps))
    graph.add_node("grade", partial(grade_node, deps=deps))
    graph.add_node("extract", partial(extract_node, deps=deps))
    graph.add_node("answer", partial(answer_node, deps=deps))

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        partial(route_after_grade, deps=deps),
        {"retrieve": "retrieve", "extract": "extract"},
    )
    graph.add_edge("extract", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


class InvestigationAgent:
    """Same interface as BaselineRAG, so evaluation and the API can swap them."""

    def __init__(self, deps: Deps):
        self.graph = build_graph(deps)

    def answer(self, question: str) -> RAGAnswer:
        return final_answer(self.stream(question))

    def stream(self, question: str) -> Iterator[Step | RAGAnswer]:
        """Each node as it starts and finishes (its trace entry), then the answer.

        LangGraph's "tasks" stream reports a node's start (with its input state) and
        its finish (with the keys it returned). If a node raises, the stream raises it
        after its finish event, like invoke() would.
        """
        started: dict[str, float] = {}
        for task in self.graph.stream({"question": question}, stream_mode="tasks"):
            name = task["name"]
            if "input" in task:  # the node starts
                started[task["id"]] = time.perf_counter()
                hop = task["input"].get("hop", 0)
                yield Step(name, "start", {"round": hop + 1} if name == "retrieve" else {})
            elif task["error"] is None:  # it finished; every node appends one trace entry
                update = task["result"]
                yield Step(name, "done", {**update["trace"][-1],
                                          "ms": elapsed_ms(started.pop(task["id"]))})  # fmt: skip
                if "result" in update:
                    yield update["result"]
