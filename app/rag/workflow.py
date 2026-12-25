
# import logging
# from typing import Literal
# from langchain_groq import ChatGroq
# from langchain_tavily import TavilySearch
# from langgraph.graph import StateGraph, START, END
# from app.core.config import get_settings
# from app.rag.state import AgentState, RouteDecision, EvidenceGrade
# from app.rag.hybrid_retriever import hybrid_retrieve

# logger = logging.getLogger(__name__)

# settings = get_settings()

# _llm = None
# # --------------------------------------------------
# # LLM
# # --------------------------------------------------

# def llm():

#     global _llm

#     if _llm is None:

#         if not settings.groq_api_key:
#             raise RuntimeError("GROQ_API_KEY is missing")

#         _llm = ChatGroq(
#             model=settings.model,
#             temperature=0,
#             api_key=settings.groq_api_key
#         )

#     return _llm


# def web_search_tool():
#     global _web_search
#     if _web_search is None:
#         if not settings.tavily_api_key:
#             raise RuntimeError("TAVILY_API_KEY is missing")
#         _web_search = TavilySearch(
#             tavily_api_key=settings.tavily_api_key,
#             max_results=5,
#             topic="general",
#             include_answer=True,
#             include_raw_content=False,
#         )
#     return _web_search

# def add_trace(state: AgentState, message: str):
#     return [*state.get("trace", []), message]

# def route_question(state: AgentState):
#     router = llm().with_structured_output(RouteDecision, method="json_mode")
#     decision = router.invoke(f"""
# You route messages for an enterprise IT support assistant.
# Use kb for questions about company IT policies, VPN, password reset, MFA, laptop setup,
# software access, security, email, devices, troubleshooting, or technology support.
# Use direct only for greetings, thanks, or casual chat that needs no company knowledge.
# Question: {state['question']}
# Return valid JSON like {{"route":"kb"}}.
# """)
#     return {"source_used": decision.route, "trace": add_trace(state, f"Router → {decision.route.upper()}")}

# def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
#     return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"

# def retrieve_kb(state: AgentState):
#     docs = hybrid_retrieve(state["current_query"])

#     return {
#         "kb_docs": docs,
#         "trace": add_trace(
#             state,
#             f"Hybrid retrieval + RRF + Cross-Encoder → {len(docs)} chunks"
#         )
#     }

# def grade_kb(state: AgentState):
#     grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
#     context = "\n\n".join(f"Source: {d.metadata.get('source','unknown')}\n{d.page_content}" for d in state["kb_docs"])
#     grade = grader.invoke(f"""
# You grade evidence for an enterprise IT support assistant.
# Question: {state['question']}
# Private company KB evidence:\n{context}
# Return good only if the evidence is sufficient to answer confidently and specifically.
# Otherwise return weak. JSON: {{"grade":"good"}} or {{"grade":"weak"}}.
# """)
#     return {"kb_grade": grade.grade, "trace": add_trace(state, f"KB evidence grade → {grade.grade.upper()}")}

# def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
#     return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"

# def search_web(state: AgentState):
#     result = web_search_tool().invoke({"query": state["current_query"]})
#     lines, citations = [], []
#     if isinstance(result, dict):
#         if result.get("answer"):
#             lines.append("Search answer: " + result["answer"])
#         for item in result.get("results", []):
#             title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
#             lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
#             citations.append({"title": title or url, "url": url, "type": "web"})
#     else:
#         lines.append(str(result))
#     return {
#         "web_results": "\n\n".join(lines),
#         "citations": citations,
#         "source_used": "web",
#         "trace": add_trace(state, "Web fallback → Tavily search"),
#     }

# def grade_web(state: AgentState):
#     grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
#     grade = grader.invoke(f"""
# Question: {state['question']}
# Web evidence:\n{state['web_results']}
# Return good if the evidence is sufficient and directly relevant; otherwise weak.
# Return valid JSON like {{"grade":"good"}}.
# """)
#     return {"web_grade": grade.grade, "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}")}

# def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
#     if state["web_grade"] == "good":
#         return "generate_from_web"
#     if state["retry_count"] < settings.max_retries:
#         return "rewrite_query"
#     return "insufficient"

# def rewrite_query(state: AgentState):
#     rewritten = llm().invoke(f"""
# Rewrite this IT support question for better private knowledge retrieval and vendor web search.
# Preserve intent, add useful technical keywords, do not answer, return only the query.
# Question: {state['question']}
# """).content.strip()
#     return {
#         "current_query": rewritten,
#         "retry_count": state["retry_count"] + 1,
#         "trace": add_trace(state, f"Query rewrite → {rewritten}"),
#     }

# def generate_from_kb(state: AgentState):
#     context = "\n\n".join(f"[Source: {d.metadata.get('source','unknown')}]\n{d.page_content}" for d in state["kb_docs"])
#     answer = llm().invoke(f"""
# You are an enterprise IT support copilot. Answer ONLY from the private company KB below.
# Be concise, actionable, and safe. If steps are present, present them clearly.
# Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
# Question: {state['question']}\n\nPrivate KB:\n{context}
# """).content
#     citations = []
#     seen = set()
#     for d in state["kb_docs"]:
#         src = d.metadata.get("source", "Private KB")
#         if src not in seen:
#             seen.add(src)
#             citations.append({"title": src.split("/")[-1], "url": "", "type": "private_kb"})
#     return {"answer": answer, "source_used": "private_kb", "citations": citations, "trace": add_trace(state, "Answer generation → PRIVATE KB")}

# def generate_from_web(state: AgentState):
#     answer = llm().invoke(f"""
# You are an enterprise IT support copilot. The private company KB was insufficient.
# Answer ONLY from the web evidence below. Clearly say this is external web information and may need IT validation before changing company-managed systems.
# Question: {state['question']}\n\nWeb evidence:\n{state['web_results']}
# """).content
#     return {"answer": answer, "source_used": "web_search", "trace": add_trace(state, "Answer generation → WEB SEARCH")}

# def direct_answer(state: AgentState):
#     answer = llm().invoke(f"Respond briefly and naturally to: {state['question']}").content
#     return {"answer": answer, "source_used": "direct", "trace": add_trace(state, "Direct response → no retrieval")}

# def insufficient(state: AgentState):
#     return {
#         "answer": "I couldn't find enough reliable evidence in the company knowledge base or external search to answer confidently. Please contact the IT help desk or provide more details.",
#         "source_used": "insufficient_evidence",
#         "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
#     }

# def build_graph():
#     graph = StateGraph(AgentState)
#     for name, fn in {
#         "route_question": route_question,
#         "retrieve_kb": retrieve_kb,
#         "grade_kb": grade_kb,
#         "search_web": search_web,
#         "grade_web": grade_web,
#         "rewrite_query": rewrite_query,
#         "generate_from_kb": generate_from_kb,
#         "generate_from_web": generate_from_web,
#         "direct_answer": direct_answer,
#         "insufficient": insufficient,
#     }.items():
#         graph.add_node(name, fn)

#     graph.add_edge(START, "route_question")
#     graph.add_conditional_edges("route_question", route_after_router, {
#         "retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"
#     })
#     graph.add_edge("retrieve_kb", "grade_kb")
#     graph.add_conditional_edges("grade_kb", after_kb, {
#         "generate_from_kb": "generate_from_kb", "search_web": "search_web"
#     })
#     graph.add_edge("search_web", "grade_web")
#     graph.add_conditional_edges("grade_web", after_web, {
#         "generate_from_web": "generate_from_web", "rewrite_query": "rewrite_query", "insufficient": "insufficient"
#     })
#     graph.add_edge("rewrite_query", "retrieve_kb")
#     graph.add_edge("generate_from_kb", END)
#     graph.add_edge("generate_from_web", END)
#     graph.add_edge("direct_answer", END)
#     graph.add_edge("insufficient", END)
#     return graph.compile()

# agent_graph = build_graph()

# def ask(question: str):
#     initial: AgentState = {
#         "question": question,
#         "current_query": question,
#         "kb_docs": [],
#         "web_results": "",
#         "kb_grade": "",
#         "web_grade": "",
#         "answer": "",
#         "source_used": "",
#         "retry_count": 0,
#         "trace": [],
#         "citations": [],
#     }
#     return agent_graph.invoke(initial)

from typing import Literal

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_groq import ChatGroq

from app.core.config import get_settings
from app.rag.state import AgentState
from app.agents.supervisor import supervisor_agent, get_llm
from app.agents.specialists import AGENT_REGISTRY


settings = get_settings()


# --------------------------------------------------
# SUPERVISOR ROUTING
# --------------------------------------------------

def route_after_supervisor(state: AgentState):

    if state["route"] == "direct":
        return "direct_answer"

    return "dispatch_agents"


# --------------------------------------------------
# DYNAMIC PARALLEL AGENT EXECUTION
# --------------------------------------------------

def dispatch_agents(state: AgentState):

    node_mapping = {
        "knowledge": "knowledge",
        "troubleshooting": "troubleshooting",
        "policy": "policy",
        "research": "research_node"
    }

    return [
        Send(
            node_mapping[agent_name],
            state
        )
        for agent_name in state["planned_agents"]
    ]


# --------------------------------------------------
# SPECIALIST NODE WRAPPER
# --------------------------------------------------

def run_specialist(state: AgentState, agent_name: str):

    return AGENT_REGISTRY[agent_name](state)


def knowledge_node(state):
    return run_specialist(state, "knowledge")


def troubleshooting_node(state):
    return run_specialist(state, "troubleshooting")


def policy_node(state):
    return run_specialist(state, "policy")


def research_node(state):
    return run_specialist(state, "research")


# --------------------------------------------------
# EVIDENCE ASSESSMENT
# --------------------------------------------------

def assess_results(state: AgentState):

    results = state.get("agent_results", [])

    knowledge = next(
        (
            item for item in results
            if item["agent"] == "knowledge"
        ),
        None
    )

    research = any(
        item["agent"] == "research"
        for item in results
    )

    if knowledge and knowledge["status"] == "weak" and not research:

        return {
            "trace": [
                "Evidence Assessment → Private KB insufficient; "
                "triggering Tavily fallback"
            ]
        }

    return {
        "trace": [
            "Evidence Assessment → Specialist results collected"
        ]
    }


def route_after_assessment(state: AgentState):

    results = state.get("agent_results", [])

    knowledge = next(
        (
            item for item in results
            if item["agent"] == "knowledge"
        ),
        None
    )

    research = next(
    (
        item for item in reversed(results)
        if item["agent"] == "research"
    ),
    None
    )

    if knowledge and knowledge["status"] == "weak":

        if research is None:
            return "research_node"

        if (
            research["status"] == "weak"
            and state.get("retry_count", 0) < settings.max_retries
        ):
            return "rewrite_query"

    return "synthesize_response"

def rewrite_query(state: AgentState):

    rewritten = get_llm().invoke(f"""
Rewrite the following IT support question for better
external web search.

Preserve the original intent and add relevant technical
keywords. Do not answer the question.

Question: {state['question']}

Return only the rewritten search query.
""").content.strip()

    return {
        "current_query": rewritten,
        "retry_count": state.get("retry_count", 0) + 1,
        "trace": [
            f"Query Rewriting → {rewritten}"
        ]
    }

# --------------------------------------------------
# RESPONSE SYNTHESIS
# --------------------------------------------------

def synthesize_response(state: AgentState):

    results = state.get("agent_results", [])

    agent_context = []

    for item in results:

        agent_context.append(
            f"""
Agent: {item['agent']}
Status: {item['status']}
Result:
{item['content']}
"""
        )

    context = "\n\n".join(agent_context)

    has_web = any(
        item["agent"] == "research"
        for item in results
    )

    has_private_kb = any(
        item["agent"] == "knowledge"
        and item["status"] == "good"
        for item in results
    )

    answer = get_llm().invoke(f"""
You are the final response synthesis component of an
Enterprise IT Support Agentic RAG system.

You have received outputs from multiple specialist agents.

Your responsibilities:

1. Combine relevant specialist findings.
2. Remove duplicated information.
3. Maintain a logical and actionable response.
4. Prioritise verified private company KB information
   for company-specific policies and procedures.
5. Use external research only as supplementary information.
6. Clearly distinguish external information from company policy.
7. Never invent unsupported facts.
8. If evidence is insufficient, explain the limitation.

User question:
{state['question']}

Specialist outputs:
{context}

Answer the user directly.
""").content

    citations = []

    for item in results:

        for source in item.get("sources", []):

            if isinstance(source, dict):
                citations.append(source)

            else:
                citations.append({
                    "title": str(source),
                    "url": "",
                    "type": "private_kb"
                })

    unique = []
    seen = set()

    for citation in citations:

        key = citation.get("url") or citation.get("title")

        if key and key not in seen:
            seen.add(key)
            unique.append(citation)

    if has_web and has_private_kb:
        source_used = "private_kb_and_web"
    elif has_web:
        source_used = "web_search"
    elif has_private_kb:
        source_used = "private_kb"
    else:
        source_used = "specialist_analysis"

    return {
        "answer": answer,
        "source_used": source_used,
        "citations": unique,
        "trace": [
            "Response Synthesis → Specialist outputs combined"
        ]
    }


# --------------------------------------------------
# DIRECT RESPONSE
# --------------------------------------------------

def direct_answer(state: AgentState):

    answer = get_llm().invoke(
        f"Respond briefly and naturally to: {state['question']}"
    ).content

    return {
        "answer": answer,
        "source_used": "direct",
        "trace": ["Direct response → No retrieval required"]
    }


# --------------------------------------------------
# GRAPH CONSTRUCTION
# --------------------------------------------------

def build_graph():

    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_agent)

    graph.add_node("knowledge", knowledge_node)
    graph.add_node("troubleshooting", troubleshooting_node)
    graph.add_node("policy", policy_node)
    graph.add_node("research_node", research_node)

    graph.add_node("assess_results", assess_results)
    graph.add_node("synthesize_response", synthesize_response)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("direct_answer", direct_answer)

    graph.add_node(
        "dispatch_agents",
        lambda state: {}
    )

    graph.add_edge(START, "supervisor")
    graph.add_edge("rewrite_query", "research_node")

    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "direct_answer": "direct_answer",
            "dispatch_agents": "dispatch_agents"
        }
    )

    graph.add_conditional_edges(
        "dispatch_agents",
        dispatch_agents
    )

    for agent in [
        "knowledge",
        "troubleshooting",
        "policy",
        "research_node"
    ]:
        graph.add_edge(agent, "assess_results")

    graph.add_conditional_edges(
        "assess_results",
        route_after_assessment,
        {
            "research_node": "research_node",
            "synthesize_response": "synthesize_response"
        }
    )

    graph.add_edge(
        "synthesize_response",
        END
    )

    graph.add_edge(
        "direct_answer",
        END
    )

    return graph.compile()


agent_graph = build_graph()


# --------------------------------------------------
# PUBLIC ENTRY POINT
# --------------------------------------------------

# def ask(question: str):

#     initial_state: AgentState = {
#         "question": question,
#         "current_query": question,
#         "route": "",
#         "planned_agents": [],
#         "agent_results": [],
#         "answer": "",
#         "source_used": "",
#         "citations": [],
#         "retry_count": 0,
#         "trace": []
#     }

#     return agent_graph.invoke(initial_state)
def ask(question: str):

    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "route": "",
        "planned_agents": [],
        "agent_results": [],
        "answer": "",
        "source_used": "",
        "citations": [],
        "retry_count": 0,
        "trace": []
    }

    return agent_graph.invoke(
        initial_state,
        config={
            "run_name": "IT Support Agentic RAG",
            "tags": ["it-support", "local"],
            "metadata": {
                "application": "IT Support Copilot"
            }
        }
    )
