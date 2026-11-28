"""코드를 임시 .py 파일로 써서 별도 프로세스로 실행한다. sandbox 는 없다."""
import os
import subprocess
import sys
import tempfile

FEEDBACK_MAX_CHARS = 1500


def execute(code, timeout=10):
    """(is_passing, feedback) 를 돌려준다. 종료 코드 0 이면 통과."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "snippet.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, path], cwd=tmp, capture_output=True, timeout=timeout,
                text=True, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return False, f"Timeout: the code did not finish within {timeout} seconds."
    if proc.returncode == 0:
        return True, "All tests passed."
    return False, proc.stderr.strip()[-FEEDBACK_MAX_CHARS:] or f"Exit code {proc.returncode}."
