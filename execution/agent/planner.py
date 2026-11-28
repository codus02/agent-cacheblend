"""Planner: round 수와 round별 Actor/Critic 지시를 정한다. sample당 1회만 호출된다."""
import re
from dataclasses import dataclass

ROUNDS_RE = re.compile(r"ROUNDS\s*:\s*(\d+)", re.I)
STEP_RE = re.compile(r"ROUND\s*(\d+)\s*(ACTOR|CRITIC)\s*:\s*(.+)", re.I)
DEFAULT_ROUNDS = 2  # 파싱이 전부 실패했을 때


@dataclass
class Plan:
    rounds: int
    actor_steps: list
    critic_steps: list
    parse_failed: bool = False


def parse_plan(output, prompt_set, max_rounds):
    steps = {(int(k), role.lower()): text.strip() for k, role, text in STEP_RE.findall(output)}
    match = ROUNDS_RE.search(output)
    if match:
        rounds = int(match.group(1))
    elif steps:
        rounds = max(k for k, _ in steps)  # ROUNDS 줄이 없으면 가장 큰 round 번호
    else:
        rounds = DEFAULT_ROUNDS
    rounds = min(max(rounds, 1), max_rounds)
    return Plan(
        rounds=rounds,
        actor_steps=[steps.get((r, "actor"), prompt_set.default_actor_step) for r in range(1, rounds + 1)],
        critic_steps=[steps.get((r, "critic"), prompt_set.default_critic_step) for r in range(1, rounds + 1)],
        parse_failed=not match and not steps,
    )


class Planner:
    def __init__(self, llm, prompt_set, max_new_tokens):
        self.llm, self.prompt_set, self.max_new_tokens = llm, prompt_set, max_new_tokens

    def run(self, task, max_rounds):
        """(Plan, call) 을 돌려준다. call 은 LLM 측정 dict + role, output."""
        messages = [
            {"role": "system", "content": self.prompt_set.get_constraint("planner")},
            {"role": "user", "content": self.prompt_set.planner_prompt(task)},
        ]
        text, metrics = self.llm.generate(messages, self.max_new_tokens)
        return parse_plan(text, self.prompt_set, max_rounds), {"role": "planner", **metrics, "output": text}
