
import logging

from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from app.core.config import get_settings
from app.rag.state import EvidenceGrade
from app.rag.hybrid_retriever import hybrid_retrieve


logger = logging.getLogger(__name__)
settings = get_settings()

_llm = None
_web_search = None


def get_llm():
    global _llm

    if _llm is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing")

        _llm = ChatGroq(
            model=settings.model,
            temperature=0,
            api_key=settings.groq_api_key
        )

    return _llm


def get_web_search():
    global _web_search

    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")

        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False
        )

    return _web_search


def retrieve_context(query):

    docs = hybrid_retrieve(query)

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n"
        f"{doc.page_content}"
        for doc in docs
    )

    sources = list(dict.fromkeys(
        doc.metadata.get("source", "Private KB")
        for doc in docs
    ))

    return context, sources


def grade_evidence(query, context):

    grader = get_llm().with_structured_output(
        EvidenceGrade,
        method="json_mode"
    )

    result = grader.invoke(f"""
You are an evidence evaluation agent.

Evaluate whether the supplied private knowledge base
contains sufficient information to answer the question.

Question:
{query}

Evidence:
{context}

Return good only when the evidence is relevant and sufficient.
Otherwise return weak.
Return your response in valid JSON format matching the EvidenceGrade schema.
""")

    return result.grade


# --------------------------------------------------
# KNOWLEDGE AGENT
# --------------------------------------------------

def knowledge_agent(state):

    query = state["current_query"]

    context, sources = retrieve_context(query)

    grade = grade_evidence(query, context)

    return {
        "agent_results": [{
            "agent": "knowledge",
            "status": grade,
            "content": context,
            "sources": sources
        }],
        "trace": [
            f"Knowledge Agent → Retrieved {len(sources)} sources; "
            f"evidence: {grade.upper()}"
        ]
    }


# --------------------------------------------------
# TROUBLESHOOTING AGENT
# --------------------------------------------------

def troubleshooting_agent(state):

    query = state["current_query"]

    context, sources = retrieve_context(query)

    answer = get_llm().invoke(f"""
You are an Enterprise IT Troubleshooting Specialist.

Analyse the user's technical problem using the private
knowledge base evidence.

Your responsibilities:

1. Identify the likely technical issue.
2. Explain possible causes.
3. Provide troubleshooting steps in sequence.
4. Mention precautions before risky changes.
5. Do not invent company-specific procedures.

If the evidence is insufficient, clearly state what
additional information is required.

User problem:
{query}

Private knowledge base evidence:
{context}
""").content

    return {
        "agent_results": [{
            "agent": "troubleshooting",
            "status": "completed",
            "content": answer,
            "sources": sources
        }],
        "trace": [
            "Troubleshooting Agent → Technical diagnosis completed"
        ]
    }


# --------------------------------------------------
# POLICY AGENT
# --------------------------------------------------

def policy_agent(state):

    query = state["current_query"]

    context, sources = retrieve_context(query)

    answer = get_llm().invoke(f"""
You are an Enterprise IT Policy Specialist.

Analyse the user's query against the supplied company
knowledge base.

Your responsibilities:

1. Identify relevant company policies.
2. Extract applicable rules and restrictions.
3. Explain compliance requirements.
4. Highlight policy conflicts or missing evidence.
5. Never invent company policy.

User query:
{query}

Company policy evidence:
{context}
""").content

    return {
        "agent_results": [{
            "agent": "policy",
            "status": "completed",
            "content": answer,
            "sources": sources
        }],
        "trace": [
            "Policy Agent → Policy analysis completed"
        ]
    }


# --------------------------------------------------
# RESEARCH AGENT - TAVILY
# --------------------------------------------------

def research_agent(state):

    query = state["current_query"]

    result = get_web_search().invoke({
        "query": query
    })

    lines = []
    citations = []

    if isinstance(result, dict):

        if result.get("answer"):
            lines.append(
                "Search answer: " + result["answer"]
            )

        for item in result.get("results", []):

            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content", "")

            lines.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Content: {content}"
            )

            if url:
                citations.append({
                    "title": title or url,
                    "url": url,
                    "type": "web"
                })

    else:
        lines.append(str(result))

    web_context = "\n\n".join(lines)

    grade = grade_evidence(query, web_context)

    return {
        "agent_results": [{
            "agent": "research",
            "status": grade,
            "content": web_context,
            "sources": citations
        }],
        "trace": [
            f"Research Agent → Tavily evidence: {grade.upper()}"
        ]
    }


# --------------------------------------------------
# AGENT DISPATCHER
# --------------------------------------------------

AGENT_REGISTRY = {
    "knowledge": knowledge_agent,
    "troubleshooting": troubleshooting_agent,
    "policy": policy_agent,
    "research": research_agent
}
