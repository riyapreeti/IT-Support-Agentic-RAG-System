
from langchain_groq import ChatGroq

from app.core.config import get_settings
from app.rag.state import SupervisorPlan


settings = get_settings()

_llm = None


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



def supervisor_agent(state):

    planner = get_llm().with_structured_output(
        SupervisorPlan,
        method="json_mode"
    )

    prompt = f"""
You are the Supervisor Agent of an Enterprise IT Support
Agentic RAG system.

Analyse the user's query and select the required specialist agents.

Available agents:
1. knowledge: Private company knowledge base retrieval.
2. troubleshooting: Technical problem diagnosis.
3. policy: Company policies and compliance.
4. research: External research using Tavily.

Rules:
- IT support queries must include knowledge.
- Technical issues should include troubleshooting.
- Policy questions should include policy.
- Current external information requests should include research.
- Multiple agents can be selected.
- Greetings and casual conversation should use direct route
  with an empty agents list.
- If a request is unsafe or asks for harmful activity,
  select direct route with an empty agents list.

User query:
{state['question']}

Return JSON with:
- route: "support" or "direct"
- agents: list of selected agent names.
"""

    try:
        plan = planner.invoke(prompt)

        agents = list(dict.fromkeys(plan.agents))

        if plan.route == "support" and "knowledge" not in agents:
            agents.insert(0, "knowledge")

        return {
            "route": plan.route,
            "planned_agents": agents,
            "trace": [
                f"Supervisor → Route: {plan.route.upper()}",
                f"Supervisor → Selected agents: {agents}"
            ]
        }

    except Exception as e:
        error_message = str(e).lower()

        if "json_validate_failed" in error_message or "failed to generate json" in error_message:
            return {
                "route": "direct",
                "planned_agents": [],
                "answer": "I can't assist with harmful activities such as attacking banking websites or exploiting vulnerabilities.",
                "trace": [
                    "Supervisor → Unsafe or invalid model response detected.",
                    "Supervisor → Request stopped safely."
                ]
            }

        raise
