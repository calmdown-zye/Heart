"""여러 설정 × 여러 seed 실험을 한 번에 돌리는 스크립트.

실행 예) HEART 폴더에서
    # 1) 무엇이 돌아갈지 확인만 (실행 안 함)
    python my_project/sweep.py --init runs/abs_deal_s0/params_final.pkl --dry-run
    # 출력 예)
    #   [plan] 21 runs (7 configs × seeds [0, 1, 2]), 0 already done
    #   ppo_cont_s0      python my_project/train_ppo.py --init ... --out runs/sweep/ppo_cont_s0
    #   marl_s0          python my_project/train_marl.py --init-actor ... --out runs/sweep/marl_s0
    #   ...

    # 2) 지금 잡은 GPU 하나에서 차례로 실행 (srun 세션 안, tmux 권장)
    python my_project/sweep.py --init runs/abs_deal_s0/params_final.pkl --mode local --gpus 0

    # 3) 한 GPU에 2개씩 동시에 (A6000/A10 메모리면 충분)
    python my_project/sweep.py --init runs/abs_deal_s0/params_final.pkl --mode local --gpus 0 --per-gpu 2

    # 4) sbatch로 run마다 GPU 하나씩 따로 제출 (가장 빠름)
    python my_project/sweep.py --init runs/abs_deal_s0/params_final.pkl --mode sbatch \
        --partition <gpu파티션> --conda-sh ~/miniconda3/etc/profile.d/conda.sh

    # 일부만: --only marl marl_localV   /   seed 바꾸기: --seeds 0 1 2 3 4
    # 이미 끝난 run(params_final.pkl 존재)은 자동으로 건너뜀 → 중간에 죽어도 같은 명령으로 재개

끝나면 analyze_sweep.py 로 seed 단위 비교표를 만든다.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent

# ------------------------------------------------------------------ 실험 설정
# 이름: (스크립트, 추가 인자)
# 모두 같은 체크포인트(--init)에서 시작하고, 같은 batch(512 env × 128 step) × 3000 update.
CONFIGS = {
    # 대조군: single-agent PPO, rule-hard ×3 상대로 계속 학습
    "ppo_cont": ("train_ppo.py", []),
    # MARL 기본: self-play 0.4 / pool 0.3 / rule 0.3, central critic, belief η=0.1
    "marl": ("train_marl.py", []),
    # CTDE 효과: critic 이 손패 정보를 못 보게
    "marl_localV": ("train_marl.py", ["--critic", "local"]),
    # belief 보조학습 효과
    "marl_nobelief": ("train_marl.py", ["--belief-coef", "0"]),
    # 순수 self-play: 학습 중 rule bot 을 한 번도 안 봄 → rule bot 상대는 처음 보는 상대
    "marl_selfplay": ("train_marl.py", ["--p-self", "1", "--p-pool", "0", "--p-rule", "0"]),
    # rule bot 비중을 높인 MARL: "MARL 이 진 이유가 rule bot 샘플 부족인가?"
    "marl_ruleheavy": ("train_marl.py", ["--p-self", "0.2", "--p-pool", "0.2", "--p-rule", "0.6"]),
    # SPIRAL 식 제로섬 변환 보상: r_i = -(d_i - 상대 평균)/26
    "marl_rel": ("train_marl.py", ["--reward", "rel"]),
    # ---- 2차 실험 (rule bot 비중 곡선 + 교란 제거 대조군) ----
    # rule bot 비중 0.8
    "marl_rule80": ("train_marl.py", ["--p-self", "0.1", "--p-pool", "0.1", "--p-rule", "0.8"]),
    # rule bot 만 (self-play·pool 없음, easy:medium:hard = 0.2:0.3:0.5 를 매 match 무작위로)
    # → "다양한 rule bot 만으로 충분한가?" ruleheavy 와 비교하면 self-play 의 순수 기여가 나옴
    "marl_rule100": ("train_marl.py", ["--p-self", "0", "--p-pool", "0", "--p-rule", "1"]),
    # single-agent PPO, 상대 = (easy, medium, hard) 고정 라인업 → hard 만 본 ppo_cont 와 비교
    "ppo_mix": ("train_ppo.py", ["--opponents", "easy,medium,hard"]),
}

COMMON = ["--num-envs", "512", "--rollout-len", "128", "--updates", "3000"]


def build_command(name, seed, a):
    script, extra = CONFIGS[name]
    out = Path(a.out_root) / f"{name}_s{seed}"
    init_flag = "--init" if script == "train_ppo.py" else "--init-actor"
    # --init none → 체크포인트 없이 무작위 초기화에서 시작 (scratch)
    init_args = [] if a.init.lower() == "none" else [init_flag, a.init]
    cmd = [sys.executable, str(HERE / script), *init_args, "--seed", str(seed),
           *COMMON, "--save-every", str(a.save_every), *extra, "--out", str(out)]
    if a.override:
        cmd += shlex.split(a.override)  # 뒤에 오는 값이 앞의 값을 덮어씀 (argparse 규칙)
    return out, cmd


def is_done(out: Path) -> bool:
    return (out / "params_final.pkl").exists()


# ------------------------------------------------------------------ 실행기
def run_local(jobs, a):
    """GPU 목록 × per-gpu 개의 슬롯에 job 을 채워 넣으며 실행."""
    slots = [g for g in a.gpus for _ in range(a.per_gpu)]
    running = {}  # slot index -> (name, Popen, log file)
    queue = list(jobs)
    Path("logs").mkdir(exist_ok=True)
    while queue or running:
        for s, gpu in enumerate(slots):
            if s in running or not queue:
                continue
            name, out, cmd = queue.pop(0)
            log = open(f"logs/{a.tag}_{name}.log", "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       XLA_PYTHON_CLIENT_PREALLOCATE="false")
            print(f"[start] {name} on GPU {gpu} → logs/{a.tag}_{name}.log", flush=True)
            running[s] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
        time.sleep(10)
        for s in list(running):
            name, proc, log = running[s]
            if proc.poll() is not None:
                log.close()
                status = "ok" if proc.returncode == 0 else f"FAILED (code {proc.returncode})"
                print(f"[end]   {name}: {status}", flush=True)
                del running[s]


SBATCH_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --time={time}
#SBATCH --mem={mem}
#SBATCH --output=logs/{tag}_{name}.log
source {conda_sh}
conda activate {conda_env}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd {cwd}
{cmd}
"""


def run_sbatch(jobs, a):
    Path("logs").mkdir(exist_ok=True)
    script_dir = Path("logs") / "sbatch"
    script_dir.mkdir(parents=True, exist_ok=True)
    for name, out, cmd in jobs:
        path = script_dir / f"{a.tag}_{name}.sh"
        path.write_text(SBATCH_TEMPLATE.format(
            job=f"heart-{name}"[:30], partition=a.partition, time=a.time, mem=a.mem,
            tag=a.tag, name=name, conda_sh=a.conda_sh, conda_env=a.conda_env,
            cwd=os.getcwd(), cmd=" ".join(shlex.quote(c) for c in cmd)))
        res = subprocess.run(["sbatch", str(path)], capture_output=True, text=True)
        print(f"[sbatch] {name}: {res.stdout.strip() or res.stderr.strip()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True,
                   help="모든 run 의 시작 체크포인트 (예: runs/abs_deal_s0/params_final.pkl), 'none' 이면 처음부터 학습")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--only", nargs="+", default=None, choices=list(CONFIGS), help="일부 설정만")
    p.add_argument("--out-root", default="runs/sweep")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--override", default="", help='모든 run 에 덧붙일 인자, 예: "--updates 1000"')
    p.add_argument("--mode", default="local", choices=["local", "sbatch"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tag", default="sweep", help="로그 파일 이름 앞부분")
    # local
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--per-gpu", type=int, default=1)
    # sbatch
    p.add_argument("--partition", default="<gpu파티션>")
    p.add_argument("--time", default="04:00:00")
    p.add_argument("--mem", default="32G")
    p.add_argument("--conda-sh", default="~/miniconda3/etc/profile.d/conda.sh")
    p.add_argument("--conda-env", default="rl-class")
    a = p.parse_args()

    names = a.only or list(CONFIGS)
    jobs, done = [], 0
    for seed in a.seeds:          # seed 바깥 루프: 일찍 끝난 seed 들로 먼저 비교 가능
        for name in names:
            out, cmd = build_command(name, seed, a)
            if is_done(out):
                done += 1
                continue
            jobs.append((f"{name}_s{seed}", out, cmd))
    print(f"[plan] {len(jobs) + done} runs ({len(names)} configs × seeds {a.seeds}), {done} already done")
    for name, _, cmd in jobs:
        print(f"  {name:20} {' '.join(shlex.quote(c) for c in cmd)}")
    if a.dry_run or not jobs:
        return
    if a.mode == "local":
        run_local(jobs, a)
    else:
        if "<" in a.partition:
            sys.exit("--partition 에 실제 GPU 파티션 이름을 넣어 주세요")
        run_sbatch(jobs, a)


if __name__ == "__main__":
    main()