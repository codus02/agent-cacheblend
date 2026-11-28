"""LongBench-E (v1 의 길이 균등 버전): 다운로드 / 길이 bucket 필터 / F1 채점."""
import json
import logging
import os
import re
import string
import zipfile
from collections import Counter

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "longbench")
DEFAULT_TASKS = ["hotpotqa", "2wikimqa", "multifieldqa_en", "qasper"]
METRIC, SCALE = "f1", 100

# 공식 LongBench/config/dataset2prompt.json 의 템플릿
_PASSAGE_QA = (
    "Answer the question based on the given passages. Only give me the answer and do not output any other words."
    "\n\nThe following are given passages.\n{context}\n\n"
    "Answer the question based on the given passages. Only give me the answer and do not output any other words."
    "\n\nQuestion: {input}\nAnswer:"
)
_QASPER_INSTRUCTION = (
    "using a single phrase or sentence if possible. If the question cannot be answered based on the "
    "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
    "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation."
)
TEMPLATES = {
    "hotpotqa": _PASSAGE_QA,
    "2wikimqa": _PASSAGE_QA,
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and "
        "do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        + _QASPER_INSTRUCTION + "\n\nArticle: {context}\n\n Answer the question based on the above article "
        "as concisely as you can, " + _QASPER_INSTRUCTION + "\n\nQuestion: {input}\n\nAnswer:"
    ),
}


def _task_path(task):
    return os.path.join(DATA_DIR, "data", f"{task}_e.jsonl")


def download():
    if os.path.exists(_task_path(DEFAULT_TASKS[0])):
        return
    from huggingface_hub import hf_hub_download

    # loading script 방식 데이터셋이라 datasets.load_dataset 대신 zip 을 직접 받는다
    zip_path = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)


def parse_context_length(value):
    value = str(value).lower()
    return int(value[:-1]) * 1000 if value.endswith("k") else int(value)


def _in_bucket(task, limit, tokenizer):
    """context token 수가 (limit/2, limit] 인 sample 을 원래 순서대로 내놓는다."""
    path = _task_path(task)
    if task not in TEMPLATES:
        raise ValueError(f"task '{task}' 의 프롬프트 템플릿이 없습니다 (가능: {', '.join(TEMPLATES)})")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 가 없습니다. 먼저 python download.py 를 실행하세요.")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n = len(tokenizer(r["context"], add_special_tokens=False).input_ids)
            if limit / 2 < n <= limit:
                yield {"id": r["_id"], "task_name": task, "input": r["input"], "context": r["context"],
                       "answers": r["answers"], "context_tokens": n}


def load(args, tokenizer):
    limit = parse_context_length(args.context_length)
    streams = [_in_bucket(task, limit, tokenizer) for task in args.longbench_tasks.split(",")]
    samples = []
    # task 를 번갈아 뽑는다 (num_samples 가 작아도 여러 task 가 섞이게). 필요한 만큼만 토큰화한다.
    while streams and (args.num_samples is None or len(samples) < args.num_samples):
        for stream in list(streams):
            sample = next(stream, None)
            if sample is None:
                streams.remove(stream)
                continue
            samples.append(sample)
            if len(samples) == args.num_samples:
                break
    if args.num_samples is not None and len(samples) < args.num_samples:
        logger.warning("context 길이 (%d, %d] token 인 sample 이 %d개뿐입니다 (요청 %d개).",
                       limit // 2, limit, len(samples), args.num_samples)
    return samples


def task_text(sample):
    return TEMPLATES[sample["task_name"]].format(context=sample["context"], input=sample["input"])


def extract_answer(final_text, sample):
    return final_text.strip() or None


def auto_check(actor_text, sample):
    return ""


# --- 아래 세 함수는 공식 LongBench/metrics.py 에서 옮긴 것 ---

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def score(answer, sample):
    return float(max(qa_f1_score(answer, truth) for truth in sample["answers"]))
