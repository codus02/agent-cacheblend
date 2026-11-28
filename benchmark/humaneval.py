"""HumanEval (KVCOMM 이 쓰는 MultiPL-E 형식 161문제): load / 내부 테스트 / 채점."""
import ast
import json
import os
import re
import urllib.request

from execution.tool.python_executor import execute

URL = "https://raw.githubusercontent.com/HankYe/KVCOMM/main/datasets/humaneval/humaneval-py.jsonl"
PATH = os.path.join(os.path.dirname(__file__), "data", "humaneval-py.jsonl")
METRIC, SCALE = "pass@1", 1
TIMEOUT_S = 10

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.S)


def download():
    if os.path.exists(PATH):
        return
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    urllib.request.urlretrieve(URL, PATH)


def load(args, tokenizer):
    if not os.path.exists(PATH):
        raise FileNotFoundError(f"{PATH} 가 없습니다. 먼저 python download.py 를 실행하세요.")
    with open(PATH, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    samples = [{"id": r["name"], "task_name": "humaneval", **r} for r in records]
    return samples[:args.num_samples]


def task_text(sample):
    return sample["prompt"]


def extract_code(text):
    """마지막 python 코드 블록. 블록이 없으면 None."""
    blocks = CODE_BLOCK_RE.findall(text)
    return blocks[-1].strip() if blocks else None


def extract_answer(final_text, sample):
    """코드 블록이 없거나 문법 오류면 None (pipeline 이 마지막 Actor 답으로 대체한다)."""
    code = extract_code(final_text)
    if not code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    return code


def internal_tests(prompt):
    """docstring 의 `>>> 호출` / `기대값` 쌍을 assert 문으로 바꾼다."""
    lines = [line.strip() for line in prompt.splitlines()]
    tests = []
    for call, expected in zip(lines, lines[1:]):
        if not call.startswith(">>>") or not expected or expected.startswith(">>>"):
            continue
        test = f"assert {call[3:].strip()} == {expected}"
        try:
            ast.parse(test)
        except SyntaxError:
            continue
        tests.append(test)
    return tests


def auto_check(actor_text, sample):
    """Actor 코드를 내부 테스트로 돌린 결과 문장. 정답 테스트(sample["test"])는 쓰지 않는다."""
    code = extract_code(actor_text)
    if not code:
        return "Whether it passes internal testing? False.\nThe feedback is: No Python code block found."
    tests = internal_tests(sample["prompt"])
    if not tests:
        return "No docstring examples to run."
    passed, feedback = execute("from typing import *\n" + code + "\n\n" + "\n".join(tests), TIMEOUT_S)
    return f"Whether it passes internal testing? {passed}.\nThe feedback is: {feedback}"


def score(answer, sample):
    passed, _ = execute(f"from typing import *\n{answer}\n{sample['test']}", TIMEOUT_S)
    return float(passed)
