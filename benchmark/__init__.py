"""benchmark 모듈은 load / task_text / extract_answer / auto_check / score 와 METRIC, SCALE 을 제공한다."""
from benchmark import humaneval, longbench

BENCHMARKS = {"humaneval": humaneval, "longbench": longbench}
