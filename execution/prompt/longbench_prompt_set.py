"""LongBench 용 프롬프트. Planner system 과 user prompt 조립은 HumanEval 과 같다."""
from execution.prompt.humaneval_prompt_set import HumanEvalPromptSet

ACTOR_SYSTEM = """You answer a question using only the given text. Follow the instruction for this round.
Give the answer as briefly as possible, with no explanation.
{tool_usage}"""

CRITIC_SYSTEM = """You check an answer against the given text and make the final decision.
Reply in exactly this format:
VERDICT: ACCEPT or REVISE
FEEDBACK: <at most two sentences>
FINAL ANSWER: <only if ACCEPT: the answer alone, as short as possible>"""


class LongBenchPromptSet(HumanEvalPromptSet):
    actor_system = ACTOR_SYSTEM
    critic_system = CRITIC_SYSTEM
    default_actor_step = "Find the answer to the question in the given text."
    default_critic_step = "Check that the answer is supported by the given text."
