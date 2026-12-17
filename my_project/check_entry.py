"""제출된 entry.bin 을 우리 쪽에서 불러와 쓸 수 있는지 확인한다.

리더보드와 같은 검사(heart.contest.load_submission)를 통과하면
h2h 평가에 상대로 넣을 수 있다.

사용 예:
    python my_project/check_entry.py submissions/hyunwoo-jung/entry.bin submissions/calmdown-zye/entry.bin

출력 예:
    [hyunwoo-jung] OK  size=  412,345 B  flops/decision=  1,234,567  platforms=('cpu', 'cuda')
        sample obs -> pass logits (2, 286), play logits (2, 13)
        argmax: pass combo #17, play slot #4
    [calmdown-zye] OK  ...
"""
import sys
from pathlib import Path

import jax
import numpy as np
from jax import export

import heart.contest as c


def check(path: str) -> None:
    p = Path(path)
    name = p.parent.name  # 예: submissions/hyunwoo-jung/entry.bin -> "hyunwoo-jung"
    blob = p.read_bytes()
    try:
        # 리더보드와 같은 검사: 크기, 입력/출력 형태, 플랫폼, flops 예산, 유한값
        entry = c.load_submission(blob, name)
    except c.SubmissionError as e:
        print(f"[{name}] FAIL  {e}")
        return

    c._register()
    platforms = tuple(export.deserialize(bytearray(blob)).platforms)
    print(f"[{name}] OK  size={entry.size_bytes:>9,} B  "
          f"flops/decision={entry.flops_per_decision:>11,.0f}  platforms={platforms}")

    # 표본 관측 2개(batch=2)에 실제로 호출해 본다
    obs = c._batched(c.sample_observation(), 2)
    pass_logits, play_logits = jax.jit(entry.call)(obs)
    print(f"    sample obs -> pass logits {tuple(pass_logits.shape)}, play logits {tuple(play_logits.shape)}")
    print(f"    argmax: pass combo #{int(np.argmax(pass_logits[0]))}, play slot #{int(np.argmax(play_logits[0]))}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        check(path)