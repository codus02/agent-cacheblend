"""Actor: Planner 의 지시와 직전 round 의 답·피드백·tool 결과로 후보 답을 낸다."""


class Actor:
    def __init__(self, llm, prompt_set, max_new_tokens):
        self.llm, self.prompt_set, self.max_new_tokens = llm, prompt_set, max_new_tokens

    def run(self, task, step, prev_answer, prev_feedback, prev_tool_results):
        """(text, call) 을 돌려준다. 전체 history 가 아니라 직전 round 것만 받는다."""
        messages = [
            {"role": "system", "content": self.prompt_set.get_constraint("actor")},
            {"role": "user", "content": self.prompt_set.actor_prompt(
                task, step, prev_answer, prev_feedback, prev_tool_results)},
        ]
        text, metrics = self.llm.generate(messages, self.max_new_tokens)
        return text, {"role": "actor", **metrics, "output": text}
