from node import model_1, model_2, model_3, merge
from langgraph.graph import StateGraph
from state import State, InputState
from langgraph.graph.state import CompiledStateGraph
from langgraph.constants import START, END
from langgraph.checkpoint.memory import InMemorySaver
from schemas import SummaryModels, ModelResponse


def build_graph() -> CompiledStateGraph[State, None, InputState, SummaryModels]:
    builder = StateGraph(
        input_schema=InputState, state_schema=State, output_schema=SummaryModels
    )

    builder.add_node("model_1", model_1)
    builder.add_node("model_2", model_2)
    builder.add_node("model_3", model_3)
    builder.add_node("merge", merge)

    builder.add_edge(START, "model_1")
    builder.add_edge(START, "model_2")
    builder.add_edge(START, "model_3")

    builder.add_edge("model_1", "merge")
    builder.add_edge("model_2", "merge")
    builder.add_edge("model_3", "merge")

    builder.add_edge("merge", END)

    graph = builder.compile(checkpointer=InMemorySaver())

    return graph
