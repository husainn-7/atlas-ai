
from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END,
)


# =========================================
# SHARED WORKFLOW STATE
# =========================================

class TestState(TypedDict):

    objective: str
    completed_agents: list[str]
    execution_count: int


# =========================================
# SIMULATED AGENT NODES
# =========================================

def planner_node(state: TestState) -> dict:

    print("Executing Planner node...")

    return {
        "completed_agents": (
            state["completed_agents"] + ["planner"]
        ),
        "execution_count": (
            state["execution_count"] + 1
        ),
    }


def researcher_node(state: TestState) -> dict:

    print("Executing Researcher node...")

    return {
        "completed_agents": (
            state["completed_agents"] + ["researcher"]
        ),
        "execution_count": (
            state["execution_count"] + 1
        ),
    }


def analyst_node(state: TestState) -> dict:

    print("Executing Analyst node...")

    return {
        "completed_agents": (
            state["completed_agents"] + ["analyst"]
        ),
        "execution_count": (
            state["execution_count"] + 1
        ),
    }


# =========================================
# GRAPH CONSTRUCTION
# =========================================

def build_graph():

    builder = StateGraph(TestState)

    builder.add_node("planner", planner_node)

    builder.add_node("researcher", researcher_node)

    builder.add_node("analyst", analyst_node)

    builder.add_edge(START, "planner")

    builder.add_edge("planner", "researcher")

    builder.add_edge("researcher", "analyst")

    builder.add_edge("analyst", END)

    return builder.compile()


# =========================================
# SMOKE TEST
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - LANGGRAPH VALIDATION")
    print("=" * 60)

    print("\nConstructing workflow graph...")

    graph = build_graph()

    print("Graph compiled successfully.\n")

    initial_state = {
        "objective": "Validate ATLAS workflow orchestration.",
        "completed_agents": [],
        "execution_count": 0,
    }

    print("Invoking workflow...\n")

    result = graph.invoke(initial_state)

    print("\nFinal workflow state:")

    print(result)

    assert result["objective"] == (
        initial_state["objective"]
    )

    assert result["completed_agents"] == [
        "planner",
        "researcher",
        "analyst",
    ]

    assert result["execution_count"] == 3

    assert initial_state["completed_agents"] == []

    assert initial_state["execution_count"] == 0

    print("\nAll workflow assertions passed.")

    print("\n" + "=" * 60)
    print("LANGGRAPH VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
