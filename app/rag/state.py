
import operator
from typing import Annotated, List, Literal
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langchain_core.documents import Document


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"]


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"]


class SupervisorPlan(BaseModel):
    route: Literal["support", "direct"] = Field(
        description="Whether the request needs IT support or is casual chat."
    )

    agents: List[
        Literal["knowledge", "troubleshooting", "policy", "research"]
    ] = Field(
        description="Specialist agents required to handle the query."
    )


class AgentState(TypedDict, total=False):

    # User input
    question: str
    current_query: str

    # Supervisor planning
    route: str
    planned_agents: List[str]

    # Specialist results: parallel reducer
    agent_results: Annotated[List[dict], operator.add]

    # Existing RAG fields
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str

    # Final response
    answer: str
    source_used: str
    citations: List[dict]

    # Retry management
    retry_count: int

    # Parallel trace collection
    trace: Annotated[List[str], operator.add]