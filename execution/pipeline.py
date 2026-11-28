"""sample 하나를 Planner 1회 -> (Actor -> Critic) 최대 MAX_ROUNDS 회로 푼다.

LLM 호출 수는 1 + 2 x (실행된 round 수) 로 고정이다. tool 은 코드가 실행하며 LLM 을 더 부르지 않는다.
"""
from execution.tool import format_tool_results, run_tool_calls, truncate

MAX_ROUNDS = 3


def run_sample(sample, bench, planner, actor, critic, tools, tokenizer):
    task = bench.task_text(sample)
    calls, tool_calls = [], []

    plan, call = planner.run(task, MAX_ROUNDS)
    calls.append({"round": 0, **call})

    answer = feedback = tool_text = ""
    final_text, termination, executed = None, "max_rounds", 0
    for r in range(1, plan.rounds + 1):
        executed = r
        answer, call = actor.run(task, plan.actor_steps[r - 1], answer, feedback, tool_text)
        calls.append({"round": r, **call})

        records = run_tool_calls(answer, tools)
        tool_calls += [{"round": r, **record} for record in records]
        # HumanEval 은 여기서 docstring 예제 테스트를 자동으로 돌린다 (LongBench 는 빈 문자열)
        check = bench.auto_check(answer, sample)
        tool_text = truncate("\n".join(filter(None, [format_tool_results(records), check])), tokenizer)

        (verdict, feedback, final_text), call = critic.run(
            task, plan.critic_steps[r - 1], answer, tool_text, is_last_round=(r == plan.rounds))
        calls.append({"round": r, **call})
        if verdict == "ACCEPT":
            termination = "accepted"
            break

    final_answer = bench.extract_answer(final_text, sample) if final_text else None
    if final_answer is None:  # Critic 이 쓸 수 있는 FINAL ANSWER 를 내지 않음 -> 마지막 Actor 답
        termination = "fallback_actor"
        final_answer = bench.extract_answer(answer, sample) or answer

    return {
        "final_answer": final_answer,
        "rounds_planned": plan.rounds,
        "rounds_executed": executed,
        "termination": termination,
        "plan_parse_failed": plan.parse_failed,
        "plan": {"actor": plan.actor_steps, "critic": plan.critic_steps},
        "calls": calls,
        "tool_calls": tool_calls,
    }
