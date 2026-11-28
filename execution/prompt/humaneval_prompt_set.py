"""HumanEval 용 프롬프트. user prompt 조립 함수는 LongBench 가 그대로 물려받는다."""

PLANNER_SYSTEM = """You are the Planner in a team of three agents: Planner, Actor, Critic.
You do not solve the task yourself. Decide how many Actor-Critic rounds are needed (1 to 3)
and what the Actor and the Critic must do in each round. Use fewer rounds for easy tasks.
The Actor can use these tools: {tool_desc}
Reply in exactly this format and nothing else:
ROUNDS: <1, 2 or 3>
ROUND 1 ACTOR: <one sentence>
ROUND 1 CRITIC: <one sentence>
(repeat the two lines for each further round)"""

ACTOR_SYSTEM = """You are a programming expert. You will be given a function signature and its docstring.
Write your full implementation (restate the function signature).
Do not change the function name or the input variable types.
Use a Python code block to write your response. For example:
```python
print('Hello world!')
```
{tool_usage}"""

CRITIC_SYSTEM = """You are a test analyst and the final decision-maker.
You will be given a task, the Actor's code, and the result of running it on the docstring examples.
Point out concrete errors. If the code is correct, accept it.
Reply in exactly this format:
VERDICT: ACCEPT or REVISE
FEEDBACK: <at most three sentences>
FINAL ANSWER: <only if ACCEPT: the full implementation in one Python code block>"""


class HumanEvalPromptSet:
    planner_system = PLANNER_SYSTEM
    actor_system = ACTOR_SYSTEM
    critic_system = CRITIC_SYSTEM
    default_actor_step = "Write a complete and correct implementation of the function."
    default_critic_step = "Check the code against the docstring and the test result."

    def __init__(self, tool_desc, tool_usage):
        self.tool_desc = tool_desc    # 실제로 활성화된 tool 만 들어온다
        self.tool_usage = tool_usage

    def get_constraint(self, role):
        """역할별 system prompt."""
        if role == "planner":
            return self.planner_system.format(tool_desc=self.tool_desc)
        if role == "actor":
            return self.actor_system.format(tool_usage=self.tool_usage).strip()
        return self.critic_system

    def planner_prompt(self, task):
        return f"{task}\n\nPlan the rounds for this task."

    def actor_prompt(self, task, step, prev_answer, prev_feedback, tool_results):
        parts = [task, f"Your instruction for this round: {step}"]
        if prev_answer:
            parts.append(f"Your previous answer:\n{prev_answer}")
        if prev_feedback:
            parts.append(f"Critic feedback:\n{prev_feedback}")
        if tool_results:
            parts.append(f"Tool results:\n{tool_results}")
        return "\n\n".join(parts)

    def critic_prompt(self, task, step, actor_answer, tool_results, is_last_round):
        parts = [task, f"What to check in this round: {step}", f"Actor's answer:\n{actor_answer}"]
        if tool_results:
            parts.append(f"Tool results:\n{tool_results}")
        if is_last_round:
            parts.append("This is the final round. You must give FINAL ANSWER.")
        return "\n\n".join(parts)
