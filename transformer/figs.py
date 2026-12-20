import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import model as M
from sim import BG, FG, MUTED, CU, BL, GR, RD, dark

R = json.load(open(os.path.join(M.OUT, "results.json")))
MLP = json.load(open(os.path.join(M.sim.OUT, "results.json")))
P = M.load("params_std.pkl")
DIG = "#3a3a3a"


def save(fig, name):
    fig.savefig(os.path.join(M.OUT, name), dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


# ---------------- 1. 트랜스포머 블록 회로 지도 ----------------
def fig_map():
    fig, ax = plt.subplots(figsize=(15, 9.2), facecolor=BG); ax.set_facecolor(BG); ax.axis("off")
    B = P["blocks"][0]

    def xbar(x, y, w, h, W, title, sub):
        v = np.abs(W).max()
        ax.imshow(W.T, cmap="RdBu_r", vmin=-v, vmax=v, extent=(x, x + w, y, y + h), aspect="auto", interpolation="nearest", zorder=3)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=CU, lw=2.2, zorder=4))
        ax.text(x + w / 2, y + h + 0.18, title, ha="center", va="bottom", color=FG, fontsize=12, fontweight="bold")
        ax.text(x + w / 2, y - 0.15, sub, ha="center", va="top", color=MUTED, fontsize=9.5)

    def box(x, y, w, h, txt, ec, fc=BG, fs=11.5, dash=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=2,
                                    ls="--" if dash else "-", zorder=3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=FG, fontsize=fs, zorder=5)

    def arr(x1, y1, x2, y2, c=MUTED):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4), zorder=2)

    # 입력
    box(0.2, 4.1, 1.5, 0.9, "토큰 8개\n(가로줄)", MUTED)
    xbar(2.3, 3.6, 1.1, 1.9, P["emb"]["W"], "임베딩", "8→32")
    arr(1.7, 4.55, 2.3, 4.55)
    box(4.0, 4.1, 1.2, 0.9, "LayerNorm", DIG, "#151515")
    arr(3.4, 4.55, 4.0, 4.55)
    # Q K V
    for i, (n, yy) in enumerate((("q", 6.5), ("k", 4.0), ("v", 1.5))):
        xbar(6.0, yy, 1.4, 1.7, B[n]["W"], {"q": "Q 투영", "k": "K 투영", "v": "V 투영"}[n], "32→32")
        arr(5.2, 4.55, 6.0, yy + 0.85)
    # attention (dynamic)
    box(8.3, 5.2, 2.0, 1.6, "Q · Kᵀ\n매번 다시 써야 함", RD, "#2a0d10", dash=True)
    box(8.3, 3.2, 2.0, 1.1, "softmax\n(나눗셈)", DIG, "#151515")
    box(8.3, 1.2, 2.0, 1.6, "확률 × V\n매번 다시 써야 함", RD, "#2a0d10", dash=True)
    arr(7.4, 7.35, 8.3, 6.2); arr(7.4, 4.85, 8.3, 5.7); arr(9.3, 5.2, 9.3, 4.3); arr(9.3, 3.2, 9.3, 2.8); arr(7.4, 2.35, 8.3, 2.0)
    xbar(11.0, 1.4, 1.4, 1.7, B["o"]["W"], "출력 투영", "32→32")
    arr(10.3, 2.0, 11.0, 2.2)
    box(11.05, 4.0, 1.3, 0.8, "+ 잔차", GR, "#0d2216", fs=11)
    arr(11.7, 3.1, 11.7, 4.0)
    box(11.05, 5.3, 1.3, 0.8, "LayerNorm", DIG, "#151515", fs=10.5)
    arr(11.7, 4.8, 11.7, 5.3)
    xbar(13.0, 5.0, 1.0, 2.2, B["f1"]["W"], "FFN 1", "32→64 · ReLU")
    xbar(14.4, 5.0, 1.0, 2.2, B["f2"]["W"], "FFN 2", "64→32")
    arr(12.35, 5.7, 13.0, 6.1); arr(14.0, 6.1, 14.4, 6.1)
    box(13.4, 3.4, 1.6, 0.8, "+ 잔차 → 다음 층", GR, "#0d2216", fs=10.5)
    arr(14.9, 5.0, 14.4, 4.2)
    # legend
    lx, ly = 0.3, 9.25
    for i, (c, fc, t, d) in enumerate(((CU, BG, "크로스바 (한 번 써둠, 보정 가능)", False),
                                       (RD, "#2a0d10", "입력마다 다시 써야 함", True),
                                       (DIG, "#151515", "디지털 (나눗셈·제곱근·평균)", False),
                                       (GR, "#0d2216", "전류 합으로 가능 (덧셈)", False))):
        ax.add_patch(FancyBboxPatch((lx + i * 4.4, ly), 0.45, 0.32, boxstyle="round,pad=0.01,rounding_size=0.06", fc=fc, ec=c, lw=2,
                                    ls="--" if d else "-"))
        ax.text(lx + i * 4.4 + 0.6, ly + 0.16, t, color=FG, va="center", fontsize=10)
    ax.text(0.3, 0.35, "실제 학습된 1층 가중치를 색으로 표시 (빨강 = 양수 → G⁺, 파랑 = 음수 → G⁻)  ·  같은 블록이 2번 반복",
            color=MUTED, fontsize=9.5)
    ax.set_xlim(0, 15.7); ax.set_ylim(0, 9.75)
    save(fig, "t01_transformer_map.png")


# ---------------- 2. σ에 따른 정확도: MLP vs 트랜스포머 ----------------
def fig_sigma():
    S = R["sw_sigma"]; xs = [v * 100 for v in S["vals"]]
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    mx = [v * 100 for v in MLP["sw_sigma"]["vals"]]
    ax.plot(mx, [a[0] * 100 for a in MLP["sw_sigma"]["std"]], color="#666", lw=2, ls=":", marker="o", ms=4, label="MLP (일반 학습) · 참고")
    st = (("std", MUTED, "-", "o", "트랜스포머 · 일반 학습"), ("hwa", CU, "-", "s", "+ 하드웨어 인식 학습"),
          ("std_cal", BL, "-", "^", "+ 열별 보정"), ("hwa_cal", GR, "-", "D", "+ 둘 다"),
          ("analog_attn_hwa_cal", RD, "--", "x", "둘 다 + attention까지 아날로그"))
    for k, c, ls, mk, lab in st:
        mu = np.array([a[0] for a in S[k]]) * 100; sd = np.array([a[1] for a in S[k]]) * 100
        ax.plot(xs, mu, color=c, ls=ls, marker=mk, ms=6, lw=2.2, label=lab)
        ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.1)
    ax.axhline(R["digital"]["std"] * 100, color=FG, ls=(0, (1, 3)), lw=1)
    ax.text(40.5, R["digital"]["std"] * 100 + 0.6, "디지털 97.2%", color=FG, fontsize=9, ha="right")
    dark(ax); ax.set_ylim(40, 101); ax.set_xlabel("소자 편차 σ [%]"); ax.set_ylabel("테스트 정확도 [%]  (칩 10개 평균)")
    ax.set_title("트랜스포머는 MLP보다 소자 편차에 약하지만, 학습과 보정으로 회복된다", fontsize=13, pad=10)
    ax.legend(frameon=False, labelcolor=FG, fontsize=10, loc="lower left")
    save(fig, "t02_sigma.png")


# ---------------- 3. 블록별 민감도 + 깊이별 오차 ----------------
def fig_blocks():
    Bd = R["breakdown"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), facecolor=BG, gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    x = np.arange(len(Bd)); w = 0.38
    a0 = np.array([d["acc"] for d in Bd]) * 100; a1 = np.array([d["acc_cal"] for d in Bd]) * 100
    cols0 = [MUTED] * (len(Bd) - 1) + [RD]
    ax.bar(x - w / 2, a0, w, color=cols0, label="보정 전")
    ax.bar(x + w / 2, a1, w, color=[BL] * (len(Bd) - 1) + ["#5a1c24"], label="열별 보정 후")
    for xi, a, b, d in zip(x, a0, a1, Bd):
        ax.text(xi - w / 2, a + 0.3, f"{a:.1f}", ha="center", color=FG, fontsize=8.5)
        ax.text(xi + w / 2, b + 0.3, f"{b:.1f}" if d["n"] else "불가", ha="center", color=BL if d["n"] else RD, fontsize=8.5)
    ax.axhline(R["digital"]["std"] * 100, color=FG, ls=":", lw=1)
    labels = [f"{d['name']}\n({d['n']:,}개)" if d["n"] else d["name"] for d in Bd]
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5); dark(ax); ax.grid(axis="x", visible=False)
    ax.set_ylim(85, 99); ax.set_ylabel("정확도 [%]")
    ax.set_title("블록 하나만 열악한 칩일 때 (σ15%·8단계·ADC 4비트·IR 15%)", fontsize=12.5, pad=8)
    ax.legend(frameon=False, labelcolor=FG, fontsize=9.5, loc="lower right")
    ax = axs[1]
    T = R["trace"]; xs = np.arange(len(T["keys"]))
    names = ["임베딩", "1층\nattn", "1층\nFFN", "2층\nattn", "2층\nFFN", "출력"]
    ax.plot(xs, np.array(T["std"]) * 100, color=MUTED, marker="o", lw=2.2, label="보정 전")
    ax.plot(xs, np.array(T["std_cal"]) * 100, color=BL, marker="^", lw=2.2, label="열별 보정 후")
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9.5); dark(ax)
    ax.set_ylabel("디지털 대비 상대 오차 [%]"); ax.set_title("층을 지날수록 쌓이는 오차 (보통 칩)", fontsize=12.5, pad=8)
    ax.legend(frameon=False, labelcolor=FG, fontsize=10)
    fig.tight_layout(); save(fig, "t03_blocks.png")


# ---------------- 4. attention을 아날로그로 하면: 정확도 vs 쓰기 비용 ----------------
def fig_attn():
    W = R["sw_write"]; xs = [v * 100 for v in W["vals"]]; C = R["cost"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.4), facecolor=BG)
    ax = axs[0]
    for k, c, mk, lab in (("std", MUTED, "o", "일반 학습"), ("hwa", CU, "s", "하드웨어 인식 학습"), ("hwa_lv8", RD, "x", "하드웨어 인식 · 8단계 쓰기")):
        mu = np.array([a[0] for a in W[k]]) * 100
        ax.plot(xs, mu, color=c, marker=mk, lw=2.2, label=lab)
    dark(ax); ax.set_ylim(88, 100); ax.set_xlabel("K·V를 쓸 때마다 생기는 편차 [%]"); ax.set_ylabel("정확도 [%]")
    ax.set_title("정확도는 버틴다: 쓰기 편차 20%에서도 98.2%", fontsize=12.5, pad=8)
    ax.legend(frameon=False, labelcolor=FG, fontsize=10, loc="lower left")
    ax = axs[1]
    reads = (1 + M.NL * 6 + 1) * M.T * 0.1          # 정적 크로스바 읽기 횟수 × 약 100 ns (정착 + ADC)
    write = C["rows_per_inf"] * C["write_us_per_row"]
    vals = [reads, write]
    ax.barh([1, 0], vals, color=[CU, RD], height=0.55)
    for yi, v in zip([1, 0], vals):
        ax.text(v * 1.03, yi, f"약 {v:,.0f} µs", va="center", color=FG, fontsize=11)
    ax.set_ylim(-0.5, 1.9); ax.set_yticks([1, 0]); ax.set_yticklabels(["정적 블록 계산\n(읽기만)", f"attention용 K·V 쓰기\n({C['writes_per_inf']:,}개 소자)"], fontsize=10)
    dark(ax); ax.grid(axis="y", visible=False); ax.set_xlim(0, write * 1.3)
    ax.set_xlabel("숫자 1개 추론당 시간 [µs, 추정]")
    life = [e / 1000 / 3600 for e in C["endurance"]]
    ax.set_title(f"속도·수명이 막힌다: 쓰기가 계산보다 약 {write / reads:.0f}배 느림", fontsize=12.5, pad=8)
    ax.text(0.98, 0.95, f"소자가 견디는 쓰기 횟수 10⁶ → 초당 1,000번 추론 시 약 {life[0] * 60:.0f}분\n10⁹ → 약 {life[1] / 24:.0f}일 만에 수명 끝",
            transform=ax.transAxes, ha="right", va="top", color=RD, fontsize=10)
    fig.tight_layout(); save(fig, "t04_attention_cost.png")


# ---------------- 5. 문맥 길이에 따른 attention 연산 비중 ----------------
def fig_ops():
    O = R["ops"]; L = O["L"]
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=BG)
    for k, c, lab in (("ours", MUTED, "이번 모델 (차원 32)"), ("gpt2s", BL, "GPT-2 small급 (차원 768)"), ("llm7b", CU, "7B급 LLM (차원 4096)")):
        ax.plot(L, [100 - v * 100 for v in O[k]], color=c, marker="o", lw=2.4, label=lab)
    ax.set_xscale("log", base=2); dark(ax); ax.set_ylim(0, 102)
    ax.set_xticks(L); ax.set_xticklabels([f"{l:,}" for l in L])
    ax.set_xlabel("문맥 길이 (토큰 수)"); ax.set_ylabel("크로스바가 맡을 수 있는 연산 비율 [%]")
    ax.set_title("문맥이 길어질수록 attention 비중이 커져 아날로그가 맡는 몫이 줄어든다", fontsize=13, pad=10)
    ax.axvline(8, color="#444", ls=":"); ax.text(9, 6, "이번 실험\n(토큰 8개)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, labelcolor=FG, fontsize=10.5, loc="upper right")
    save(fig, "t05_ops_fraction.png")


if __name__ == "__main__":
    fig_map(); fig_sigma(); fig_blocks(); fig_attn(); fig_ops()
    print(sorted(f for f in os.listdir(M.OUT) if f.endswith(".png")))
