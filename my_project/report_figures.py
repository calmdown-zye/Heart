"""결과보고서 수치 그림 (그림 Ⅳ-6, Ⅴ-2, Ⅴ-3, Ⅴ-4, Ⅴ-5, 부그림 1).

실행:  forest_final 폴더에 이 파일을 두고  python report_figures.py
입력:  results/main/효과_전체.csv, results/ablation/순위지표표_반복별.csv  (run.py 결과)
       results/extra/  (extra_outputs.py 결과: M_chi, χ 값, 이용자 특성 이름 등)
출력:  results/report_figures/  chi_map.png(Ⅳ-6), effect_multiple.png(Ⅴ-2), rank_by_config.png(Ⅴ-3),
       m_chi_heatmap.png(Ⅴ-4), type_axes.png(Ⅴ-5), grade_improve.png(부그림 1), types.json
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
RES = str(ROOT / 'results') + '/'
X = str(ROOT / 'results' / 'extra') + '/'
OUT = str(ROOT / 'results' / 'report_figures') + '/'
if not Path(X, 'info.json').exists():
    sys.exit('results/extra 가 없습니다. 먼저 python extra_outputs.py 를 실행하세요 (약 5~10분).')
Path(OUT).mkdir(parents=True, exist_ok=True)


def _font():
    """Paperlogy(보고서 그림 글꼴)가 있으면 쓰고, 없으면 시스템 한글 글꼴."""
    files = fm.findSystemFonts() + [str(p) for p in ROOT.glob('fonts/*.ttf')]
    for key in ['Paperlogy', 'NotoSansCJK', 'NotoSansKR', 'malgun', 'AppleGothic', 'NanumGothic']:
        hit = [f for f in files if key.lower() in Path(f).name.lower()]
        if hit:
            for f in hit:
                fm.fontManager.addfont(f)
            return fm.FontProperties(fname=sorted(hit)[0]).get_name()
    return 'DejaVu Sans'


plt.rcParams.update({'font.family': [_font(), 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a86',
                     'axes.labelcolor': '#2b2b29', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.titleweight': 'semibold', 'axes.titlesize': 11})
BLUE, ORANGE, AQUA, RED = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
G1, G2, G3 = '#3d3d3a', '#8a8a86', '#c9c8c3'
TXT, TXT2 = '#0b0b0b', '#52514e'
SURF = '#ffffff'


def save(fig, name):
    fig.savefig(OUT + name + '.png', dpi=300, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)


eff = pd.read_csv(RES + 'main/효과_전체.csv')
eff = eff[eff.k == 5]

# ---------- 그림: 모형별 효과 차이 배수 ----------
def fig_effect():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={'width_ratios': [4, 2.2]})
    for ax, mode, models in [(axes[0], '기존', ['무작위', '참가자 많은 순', '개선율 높은 순', '본 모형']), (axes[1], '신규', ['무작위', '본 모형'])]:
        ys = np.arange(len(models))[::-1]
        for y, m in zip(ys, models):
            for k, (yy, off, filled) in enumerate([('Yadj', 0.13, True), ('Y', -0.13, False)]):
                r = eff[(eff['mode'] == mode) & (eff.y == yy) & (eff.what == m)].iloc[0]
                col = BLUE if m == '본 모형' else G2
                ax.plot([math.exp(r.lo), math.exp(r.hi)], [y + off] * 2, color=col, lw=2, solid_capstyle='round', zorder=2)
                ax.scatter([math.exp(r.est)], [y + off], s=46, zorder=3, color=col if filled else SURF, edgecolor=col, linewidth=1.6)
                if m == '본 모형':
                    ax.text(math.exp(r.hi) * 1.04, y + off, f'{math.exp(r.est):.2f}', va='center', fontsize=8.5, color=TXT)
        ax.axvline(1, color=G1, lw=1, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale('log')
        ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3]); ax.set_xticklabels(['0.5', '0.7', '1', '1.5', '2', '3'])
        from matplotlib.ticker import NullFormatter, NullLocator; ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0.4, 4.2 if mode == '기존' else 3.0)
        ax.set_yticks(ys); ax.set_yticklabels(models)
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.grid(axis='x', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True)
        ax.set_title('(가) 기존 프로그램 테스트셋' if mode == '기존' else '(나) 신규 프로그램 테스트셋', loc='left')
        ax.set_xlabel('효과 차이 배수 (로그 눈금)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='-', color=G1, markerfacecolor=G1, label='보정 (Ỹ)'),
         Line2D([], [], marker='o', ls='-', color=G1, markerfacecolor=SURF, label='보정 전 (Y)')]
    fig.legend(handles=h, loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.06), fontsize=9)
    fig.tight_layout()
    save(fig, 'effect_multiple')




# ---------- 그림: 등급 개선 효과 차이 ----------
def fig_grade():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), gridspec_kw={'width_ratios': [4, 2.2]})
    for ax, mode, models in [(axes[0], '기존', ['무작위', '참가자 많은 순', '개선율 높은 순', '본 모형']), (axes[1], '신규', ['무작위', '본 모형'])]:
        ys = np.arange(len(models))[::-1]
        for y, m in zip(ys, models):
            r = eff[(eff['mode'] == mode) & (eff.y == 'og') & (eff.what == m)].iloc[0]
            col = BLUE if m == '본 모형' else G2
            ax.barh(y, r.est * 100, height=0.5, color=col, zorder=2)
            ax.plot([r.lo * 100, r.hi * 100], [y, y], color=G1, lw=1.2, zorder=3)
            ax.text(max(r.hi * 100, r.est * 100) + 0.8, y, f'{r.est * 100:+.1f}%p', va='center', fontsize=8.5, color=TXT)
        ax.axvline(0, color=G1, lw=1)
        ax.set_yticks(ys); ax.set_yticklabels(models)
        ax.set_xlim(-18, 38 if mode == '기존' else 30)
        ax.grid(axis='x', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True)
        ax.set_title('(가) 기존 프로그램 테스트셋' if mode == '기존' else '(나) 신규 프로그램 테스트셋', loc='left')
        ax.set_xlabel('등급 개선 효과 차이 (%p)')
    fig.tight_layout()
    save(fig, 'grade_improve')


# ---------- 그림: 프로그램 특성 구성별 순위 지표 ----------
def fig_rank_config():
    t = pd.read_csv(RES + 'ablation/순위지표표_반복별.csv')
    cfg = [('무작위', '무작위 (프로그램 특성 없음)', G3), ('z_g = 기본', '기본', G2), ('z_g = 기본 + 텍스트', '기본 + 글 임베딩', ORANGE),
           ('본 모형 (활동군집, 1층, d = 4)', '기본 + 활동 정보 (본 모형)', BLUE)]
    mets = [('lift@5', 'lift@5'), ('recall@10', 'recall@10'), ('ndcg@10', 'ndcg@10')]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.1), sharey='row')
    for ri, mode in enumerate(['기존', '신규']):
        for ci, (col, lab) in enumerate(mets):
            ax = axes[ri, ci]
            for k, (key, name, c) in enumerate(cfg):
                v = t[(t['mode'] == mode) & (t.model == key)][col]
                ax.bar(k, v.mean(), width=0.68, color=c, zorder=2)
                ax.errorbar(k, v.mean(), yerr=v.std(), color=G1, lw=1, capsize=0, zorder=3)
                ax.text(k, v.mean() + v.std() + 0.006, f'{abs(v.mean()) if abs(v.mean())<5e-4 else v.mean():.3f}', ha='center', va='bottom', fontsize=7.5, color=TXT)
            ax.set_xticks([])
            ax.axhline(0, color=G1, lw=0.8)
            ax.grid(axis='y', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True)
            if ri == 0:
                ax.set_title(lab)
            if ci == 0:
                ax.set_ylabel('기존 프로그램 테스트셋' if mode == '기존' else '신규 프로그램 테스트셋', fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in cfg], loc='lower center', ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, 'rank_by_config')


# ---------- 그림: χ 지도 ----------
AX = {1: ('숙박·명상형', '당일·진행 위주형'), 2: ('명상·이완형', '인지·놀이형'), 3: ('비활동·숙박', '당일·활동 밀도 높음'),
      4: ('숙박', '회기형·신체활동형'), 5: ('', '태교·부모형'), 6: ('공예·회기형', '숙박 단기형')}


def fig_chimap():
    a = pd.read_csv(X + 'plan128_chi.csv', index_col=0)
    b = pd.read_csv(X + 'programs47_chi.csv')
    only = a[~a['설문_포함']]
    hp, npv = b[b.has_plan == 1], b[b.has_plan == 0]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75))
    for ax, (i, j) in zip(axes, [(1, 2), (3, 4), (5, 6)]):
        ax.scatter(only[f'χ{i}'], only[f'χ{j}'], s=12, color=G3, edgecolor='none', label='계획서 프로그램 (설문 자료 없음, 105개)', zorder=1)
        ax.scatter(hp[f'χ{i}'], hp[f'χ{j}'], s=24, color=BLUE, edgecolor=SURF, linewidth=0.7, label='설문 프로그램, 계획서 있음 (23개)', zorder=3)
        ax.scatter(npv[f'χ{i}'], npv[f'χ{j}'], s=24, facecolor=SURF, edgecolor=ORANGE, linewidth=1.3, label='설문 프로그램, 계획서 없음·예측값 (24개)', zorder=2)
        ax.axhline(0, color='#e6e5e0', lw=0.8, zorder=0); ax.axvline(0, color='#e6e5e0', lw=0.8, zorder=0)
        lo, hi = AX[i]; ax.set_xlabel(f'χ{i}' + (f'  {lo} ← → {hi}' if lo else f'  → {hi}'), fontsize=8)
        lo, hi = AX[j]; ax.set_ylabel(f'χ{j}' + (f'  {lo} ← → {hi}' if lo else f'  → {hi}'), fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_xlim(-3, 4); ax.set_ylim(-3, 4)
        ax.set_aspect('equal')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'chi_map')


# ---------- 그림: M_χ 히트맵 ----------
LBL = {'1': '공통 (기준 이용자)', '연령z': '연령 (+1 표준편차)', '성별=2': '여성',
       '건강=2': '건강: 건강하지 않다', '건강=3': '건강: 그저 그렇다', '건강=4': '건강: 건강하다', '건강=5': '건강: 아주 건강하다',
       '운동=1': '운동: 주 1회 미만', '운동=2': '운동: 주 1~2회', '운동=3': '운동: 주 3~4회', '운동=4': '운동: 주 4회 이상',
       '숲도움=2': '숲 건강 도움: 그렇지 않다', '숲도움=3': '숲 건강 도움: 보통', '숲도움=4': '숲 건강 도움: 그렇다', '숲도움=5': '숲 건강 도움: 매우 그렇다',
       '숲거리=2': '숲까지: 10~30분', '숲거리=3': '숲까지: 30분~1시간', '숲거리=4': '숲까지: 1시간 이상',
       '숲방문=2': '숲 방문: 연 1~2회', '숲방문=3': '숲 방문: 6개월 1~2회', '숲방문=4': '숲 방문: 월 1~2회', '숲방문=5': '숲 방문: 주 1~2회', '숲방문=6': '숲 방문: 매일'}
COLS = ['χ1\n숙박·명상\n↔ 당일·진행', 'χ2\n명상·이완\n↔ 인지·놀이', 'χ3\n비활동·숙박\n↔ 활동 밀도', 'χ4\n숙박\n↔ 회기·신체활동', 'χ5\n\n→ 태교·부모', 'χ6\n공예·회기\n↔ 숙박 단기']
COLS1 = [c.replace('\n\n', ' ').replace('\n', ' ') for c in COLS]


def fig_mchi():
    m = pd.read_csv(X + 'M_chi_mean.csv', index_col=0)
    sg = pd.read_csv(X + 'M_chi_sign.csv', index_col=0)
    cmap = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f2f1ec', '#e34948'])
    v = m.values; lim = 0.12
    fig, ax = plt.subplots(figsize=(6.4, 7.0))
    im = ax.imshow(v, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            strong = sg.values[i, j] >= 0.9
            if strong and abs(v[i, j]) >= 0.01:
                ax.text(j, i, f'{v[i, j]:+.3f}', ha='center', va='center', fontsize=7.6, color=TXT, fontweight='semibold')
            elif abs(v[i, j]) >= 0.01:
                ax.text(j, i, f'{v[i, j]:+.3f}', ha='center', va='center', fontsize=7, color='#9a9994')
    ax.set_xticks(range(6)); ax.set_xticklabels(COLS, fontsize=7.8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(m))); ax.set_yticklabels([LBL[k] for k in m.index], fontsize=8.5)
    for s in ['top', 'right', 'left', 'bottom']: ax.spines[s].set_visible(False)
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True); ax.set_yticks(np.arange(-.5, len(m), 1), minor=True)
    ax.grid(which='minor', color=SURF, lw=1.5); ax.tick_params(which='minor', length=0)
    for y in [0.5, 1.5, 2.5, 6.5, 10.5, 14.5, 17.5]:
        ax.axhline(y, color='#8a8a86', lw=0.6)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.035, pad=0.03)
    cb.set_label('성분이 1 표준편차(계획서 프로그램 128개 기준) 클 때 예측 점수 η의 변화 (파랑: 낮아짐, 빨강: 높아짐)', fontsize=8.2)
    cb.ax.tick_params(labelsize=7.5)
    save(fig, 'm_chi_heatmap')


# ---------- 대표 이용자 유형 ----------
info = json.load(open(X + 'info.json', encoding='utf-8')); NAMES = info['zu_names']


def zu(age, sex, h, ex, hp, dist, vis):
    v = np.zeros(23); v[0] = 1; v[1] = (age - info['age_mean']) / info['age_sd']
    for k, val in {'성별': sex, '건강': h, '운동': ex, '숲도움': hp, '숲거리': dist, '숲방문': vis}.items():
        nm = f'{k}={val}'
        if nm in NAMES: v[NAMES.index(nm)] = 1
    return v


TYPES = [('유형 1', '25세 남성, 건강 그저 그렇다, 운동 안 함, 숲 방문 가지 않음', zu(25, 1, 3, 0, 3, 3, 1)),
         ('유형 2', '45세 여성, 건강하다, 운동 주 1~2회, 숲 방문 월 1~2회', zu(45, 2, 4, 2, 4, 2, 4)),
         ('유형 3', '68세 여성, 건강 그저 그렇다, 운동 주 4회 이상, 숲 방문 주 1~2회', zu(68, 2, 3, 4, 5, 1, 5)),
         ('유형 4', '55세 남성, 건강하지 않다, 운동 안 함, 숲 건강 도움 매우 그렇다', zu(55, 1, 2, 0, 5, 2, 2))]


def fig_types():
    M = pd.read_csv(X + 'M_all_mean.csv', index_col=0).values
    Mx = M[:, 30:36]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.2), sharey=True)
    for ax, (nm, desc, v) in zip(axes, TYPES):
        s = v @ Mx
        ys = np.arange(6)[::-1]
        ax.barh(ys, s, height=0.6, color=[RED if x > 0 else BLUE for x in s], zorder=2)
        ax.axvline(0, color=G1, lw=0.8)
        ax.set_xlim(-0.3, 0.2); ax.set_xticks([-0.2, 0, 0.2])
        p = desc.split(', ')
        ax.set_title(nm, loc='left', fontsize=10, pad=27)
        ax.text(0.0, 1.02, ', '.join(p[:2]) + '\n' + ', '.join(p[2:]), transform=ax.transAxes, fontsize=6.8, color=TXT2, va='bottom', ha='left')
        ax.grid(axis='x', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5)
    axes[0].set_yticks(np.arange(6)[::-1]); axes[0].set_yticklabels(COLS1, fontsize=7.5)
    fig.supxlabel('활동 정보 성분이 1 표준편차(계획서 프로그램 128개 기준) 클 때 예측 점수 η의 변화 (빨강: 큰 쪽, 파랑: 작은 쪽을 더 높게 추천)', fontsize=8.0, color=TXT2)
    fig.tight_layout()
    save(fig, 'type_axes')


def type_table():
    M = pd.read_csv(X + 'M_all_mean.csv', index_col=0).values
    Zg = np.load(X + 'Zg.npy'); P = pd.read_csv(X + 'programs47_chi.csv')
    rows = []
    R = {}
    for nm, desc, v in TYPES:
        e = v @ M @ Zg.T
        R[nm] = (-e).argsort().argsort() + 1
        top = np.argsort(-e)[:5]
        rows.append((nm, desc, [P.title[j] for j in top]))
    d = pd.DataFrame(R); d['title'] = P.title
    d['up3'] = d['유형 1'] - d['유형 3']
    ch = d.sort_values('up3')
    # 기여도: 한 참가자 안에서 점수 분산 중 활동 정보 부분
    share = {}
    for nm, desc, v in TYPES:
        e = v @ M @ Zg.T; ec = v @ M[:, 30:36] @ Zg[:, 30:36].T
        share[nm] = float(np.corrcoef(e, ec)[0, 1] ** 2)
    json.dump({'rows': rows, 'up_for_type3': ch.tail(5)[['title', '유형 1', '유형 3']].values.tolist(),
               'up_for_type1': ch.head(5)[['title', '유형 1', '유형 3']].values.tolist(), 'r2_chi': share},
              open(OUT + 'types.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return rows, share


if __name__ == '__main__':
    fig_effect(); fig_grade(); fig_rank_config(); fig_chimap(); fig_mchi(); fig_types()
    print(type_table())
