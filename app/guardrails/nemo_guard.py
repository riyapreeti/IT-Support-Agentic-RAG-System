# from functools import lru_cache
# from pathlib import Path

# from nemoguardrails import Guardrails, RailsConfig
# from nemoguardrails.rails.llm.options import RailStatus


# BASE_DIR = Path(__file__).resolve().parents[2]

# GUARDRAILS_CONFIG = (
#     BASE_DIR / "config" / "guardrails"
# )


# @lru_cache(maxsize=1)
# def get_guardrails():

#     config = RailsConfig.from_path(
#         str(GUARDRAILS_CONFIG)
#     )

#     return Guardrails(config)


# def check_user_input(question: str):

#     rails = get_guardrails()

#     result = rails.check(
#         messages=[
#             {
#                 "role": "user",
#                 "content": question
#             }
#         ]
#     )

#     blocked = result.status == RailStatus.BLOCKED

#     return {
#         "blocked": blocked,
#         "rail": str(result.rail) if blocked else None
#     }