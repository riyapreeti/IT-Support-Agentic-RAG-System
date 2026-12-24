from typing import List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser

from app.core.config import get_settings


settings = get_settings()

_llm = None


class JudgeVerdict(BaseModel):

    faithfulness_score: int = Field(ge=1, le=5)

    relevance_score: int = Field(ge=1, le=5)

    completeness_score: int = Field(ge=1, le=5)

    issues: List[str] = Field(default_factory=list)


def get_llm():

    global _llm

    if _llm is None:

        _llm = ChatGroq(
            model=settings.model,
            temperature=0,
            api_key=settings.groq_api_key
        )

    return _llm


def judge_answer(question, answer, agent_results):

    # Only use primary evidence, not another agent's
    # generated interpretation.

    evidence = []

    for item in agent_results:

        if item.get("agent") in ["knowledge", "research"]:

            content = item.get("content", "")

            if content:
                evidence.append(
                    f"Source: {item['agent']}\n{content}"
                )

    if not evidence:

        return {
            "status": "skipped",
            "reason": "No primary evidence available"
        }

    evidence_text = "\n\n".join(evidence)

    parser = PydanticOutputParser(
        pydantic_object=JudgeVerdict
    )

    prompt = f"""
You are an independent LLM-as-a-Judge evaluator
for an Enterprise IT Support Agentic RAG system.

Evaluate the generated answer using the supplied evidence.

Scoring criteria:

1. Faithfulness (1-5):
   Are the claims supported by the supplied evidence?

2. Relevance (1-5):
   Does the answer directly address the user question?

3. Completeness (1-5):
   Does the answer cover the important aspects of the question?

Scoring:
1 = Very poor
2 = Poor
3 = Acceptable
4 = Good
5 = Excellent

Do not reward unsupported assumptions.
Penalise fabricated company policies or procedures.

User question:
{question}

Retrieved evidence:
{evidence_text}

Generated answer:
{answer}

{parser.get_format_instructions()}
"""

    try:

        response = get_llm().invoke(prompt)

        verdict = parser.parse(response.content)

        scores = verdict.model_dump()

        passed = (
            verdict.faithfulness_score >= 4
            and verdict.relevance_score >= 4
            and verdict.completeness_score >= 3
        )

        return {
            "status": "pass" if passed else "review",
            **scores
        }

    except Exception as exc:

        return {
            "status": "unavailable",
            "reason": str(exc)
        }
