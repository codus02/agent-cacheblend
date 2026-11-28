"""Critic: 후보 답을 검토해 VERDICT / FEEDBACK / FINAL ANSWER 를 낸다."""
import re

VERDICT_RE = re.compile(r"VERDICT\s*:\W*(ACCEPT|REVISE)", re.I)
FEEDBACK_RE = re.compile(r"FEEDBACK\s*:\s*(.*?)(?=FINAL ANSWER\s*:|\Z)", re.I | re.S)
FINAL_RE = re.compile(r"FINAL ANSWER\s*:\s*(.*)", re.I | re.S)


def parse_critic(output):
    """(verdict, feedback, final_answer). VERDICT 가 없으면 REVISE, FINAL ANSWER 가 없으면 None."""
    verdict = VERDICT_RE.search(output)
    feedback = FEEDBACK_RE.search(output)
    final = FINAL_RE.search(output)
    return (
        verdict.group(1).upper() if verdict else "REVISE",
        feedback.group(1).strip() if feedback else output.strip(),
        (final.group(1).strip() or None) if final else None,
    )


class Critic:
    def __init__(self, llm, prompt_set, max_new_tokens):
        self.llm, self.prompt_set, self.max_new_tokens = llm, prompt_set, max_new_tokens

    def run(self, task, step, actor_answer, tool_results, is_last_round):
        """((verdict, feedback, final_answer), call) 을 돌려준다."""
        messages = [
            {"role": "system", "content": self.prompt_set.get_constraint("critic")},
            {"role": "user", "content": self.prompt_set.critic_prompt(
                task, step, actor_answer, tool_results, is_last_round)},
        ]
        text, metrics = self.llm.generate(messages, self.max_new_tokens)
        return parse_critic(text), {"role": "critic", **metrics, "output": text}
