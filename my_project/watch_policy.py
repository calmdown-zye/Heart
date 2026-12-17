"""학습한 정책이 실제로 게임하는 모습을 보는 두 가지 방법.

[방법 1] 리플레이 파일 만들기 (서버에서 실행 → 파일을 내 PC로 받아서 열기)
    python my_project/watch_policy.py runs/abs_deal_s0/params_final.pkl --deals 2
    # 출력 예) replay/match.html  (브라우저로 열면 재생/일시정지/프레임 이동 가능)
    #         replay/match.gif   (발표 슬라이드용 애니메이션)
    #         [deal 1] 내 벌점=0  상대=[13, 9, 4]
    옵션: --viewer all  → 상대 손패까지 모두 보이는 디버깅 화면
          --opponents easy|medium|hard, --seed 7 (다른 카드 배분)

[방법 2] 웹 화면에서 내 정책과 직접 같이 플레이하기
    PYTHONPATH=my_project python -m heart \
        --seat "watch_policy:load(runs/abs_deal_s0/params_final.pkl)" --seat hard --seat hard
    # → 출력된 로컬 URL 을 브라우저로 열면 나 + 내 정책 + hard 2명으로 플레이
    #   (서버에서 띄웠다면 ssh -L 포트포워딩 필요: 아래 안내 참고)
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from heart.classic import observe_classic  # noqa: E402
from heart.classic_single_agent import ClassicSingleAgentObservation  # noqa: E402
from hearts_net import greedy_action  # noqa: E402


def _load_params(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- 방법 2: 웹 플레이용 좌석
def load(checkpoint: str):
    """`python -m heart --seat "watch_policy:load(<ckpt>)"` 에서 호출되는 factory.

    반환하는 함수: (state, player, key) → 환경 core 행동
        PASS 단계 → 정렬된 13장 중 3장 조합 ID (0..285)
        PLAY 단계 → 낼 카드 ID (0..51)
    예) 손패 슬롯 [0, 5, 13, ...] 에서 정책이 슬롯 1 을 고르면 → 카드 ID 5 를 반환
    """
    params = _load_params(checkpoint.strip().strip("'\""))

    @jax.jit
    def choose(state, player):
        hand = jnp.nonzero(state.game.hands[player], size=13, fill_value=-1)[0].astype(jnp.int8)
        match = observe_classic(state, player)
        safe = jnp.clip(hand.astype(jnp.int32), 0, 51)
        obs = ClassicSingleAgentObservation(
            match=match,
            pass_hand_cards=hand,
            play_hand_cards=hand,
            pass_action_mask=match.pass_action_mask,
            play_action_mask=(hand >= 0) & match.play_action_mask[safe],
        )
        slot = greedy_action(params, obs)
        return jnp.where(match.phase == heart.PASS, slot, hand[jnp.minimum(slot, 12)])

    def policy(state, player, key):
        return int(choose(state, jnp.int32(player)))

    return policy


# ---------------------------------------------------------------- 방법 1: 리플레이 파일
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--opponents", default="hard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deals", type=int, default=2, help="몇 deal 까지 기록할지 (0 = match 끝까지)")
    p.add_argument("--viewer", default="me", choices=["me", "all"])
    p.add_argument("--out", default="replay")
    p.add_argument("--no-gif", action="store_true")
    a = p.parse_args()

    params = _load_params(a.checkpoint)
    env = heart.make_classic_single_agent(pass_opponents=a.opponents, play_opponents=a.opponents)
    step = jax.jit(env.step)
    act = jax.jit(greedy_action)

    state, obs = env.reset(jax.random.key(a.seed))
    frames = [state.match]
    deals = 0
    while True:
        before = state
        state, obs, reward, terminated, info = step(state, act(params, obs))
        frames.extend(env.replay_events(before, info)[1:])
        if bool(info.deal_completed):
            deals += 1
            s = [int(x) for x in info.core.deal_scores]
            print(f"[deal {deals}] 내 벌점={s[0]}  상대={s[1:]}")
            if a.deals and deals >= a.deals:
                break
        if bool(terminated):
            print(f"[match 종료] 누적 점수={[int(x) for x in state.match.match_scores]}")
            break

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    viewer = 0 if a.viewer == "me" else None
    html = heart.save_classic_replay_html(frames, out / "match.html", viewer=viewer, fps=2.0)
    print(f"HTML 리플레이: {html}  ({len(frames)} frames)")
    if not a.no_gif:
        gif = heart.save_classic_gif(frames, out / "match.gif", viewer=viewer, duration_ms=400)
        print(f"GIF: {gif}")


if __name__ == "__main__":
    main()
