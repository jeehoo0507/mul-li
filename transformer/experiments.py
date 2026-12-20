import json, os, time
import numpy as np
import model as M
import tsim
from tsim import NOMINAL, IDEAL, Chip, acc

P = {"std": M.load("params_std.pkl"), "hwa": M.load("params_hwa.pkl")}
X, Y, XCAL = M.sim.Xte, M.sim.yte, M.sim.Xtr[:200]
SEEDS = range(10)
R = {}

def dacc(p): return float((M.forward(p, X).argmax(1) == Y).mean())
def relerr(a, b): return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))

R["digital"] = {m: dacc(P[m]) for m in P}
VARIANTS = [("std", False), ("hwa", False), ("std", True), ("hwa", True)]
vn = lambda m, c: m + ("_cal" if c else "")

# 1) 주요 표
t0 = time.time()
R["table"] = {}
for setting, cfg in (("nominal", NOMINAL), ("sigma30", dict(NOMINAL, sigma=0.30))):
    for mode in ("digital", "analog"):
        for m, c in VARIANTS:
            R["table"][f"{setting}|{mode}|{vn(m, c)}"] = acc(P[m], cfg, SEEDS, cal=c, attn=mode)
print("table", round(time.time() - t0, 1)); t0 = time.time()

# 2) σ 스윕 (하이브리드 4종 + 아날로그 attention 최선)
sig = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
R["sw_sigma"] = {"vals": sig}
for m, c in VARIANTS:
    R["sw_sigma"][vn(m, c)] = [acc(P[m], dict(NOMINAL, sigma=s), SEEDS, cal=c) for s in sig]
R["sw_sigma"]["analog_attn_hwa_cal"] = [acc(P["hwa"], dict(NOMINAL, sigma=s), SEEDS, cal=True, attn="analog") for s in sig]
print("sigma", round(time.time() - t0, 1)); t0 = time.time()

# 3) attention 쓰기 편차 스윕 (정적은 보통 칩 + 보정)
ws = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
R["sw_write"] = {"vals": ws}
for m in ("std", "hwa"):
    R["sw_write"][m] = [acc(P[m], NOMINAL, SEEDS, cal=True, attn="analog", write_sigma=s) for s in ws]
R["sw_write"]["hwa_lv8"] = [acc(P["hwa"], NOMINAL, SEEDS, cal=True, attn="analog", write_sigma=s, write_levels=8) for s in ws]
print("write", round(time.time() - t0, 1)); t0 = time.time()

# 4) 블록별 분해: 한 그룹만 열악하게, 나머지는 이상적
BAD = dict(NOMINAL, sigma=0.15, levels=8, adc=4, dac=4, beta=0.15, read=0.02)
GROUPS = {"임베딩": ["emb"], "Q·K·V 투영": [f"b{l}.{n}" for l in range(M.NL) for n in "qkv"],
          "출력 투영": [f"b{l}.o" for l in range(M.NL)], "FFN": [f"b{l}.{n}" for l in range(M.NL) for n in ("f1", "f2")],
          "head": ["head"]}
dig_out = M.forward(P["std"], X)
R["breakdown"] = []
for gname, names in GROUPS.items():
    sc = {n: BAD for n in names}
    e0, a0, e1, a1 = [], [], [], []
    for s in SEEDS:
        ch = Chip(P["std"], IDEAL, s, static_cfg=sc)
        o = ch.run(X); e0.append(relerr(o, dig_out)); a0.append((o.argmax(1) == Y).mean())
        ch.calibrate(XCAL); o = ch.run(X); e1.append(relerr(o, dig_out)); a1.append((o.argmax(1) == Y).mean())
    R["breakdown"].append(dict(name=gname, n=sum(M.get_lin(P["std"], n)["W"].size for n in names),
                               err=float(np.mean(e0)), err_cal=float(np.mean(e1)), acc=float(np.mean(a0)), acc_cal=float(np.mean(a1))))
e0, a0 = [], []
for s in SEEDS:
    ch = Chip(P["std"], dict(BAD), s, attn="analog", static_cfg={n: IDEAL for n in M.LINEARS})
    o = ch.run(X); e0.append(relerr(o, dig_out)); a0.append((o.argmax(1) == Y).mean())
R["breakdown"].append(dict(name="attention\n(매번 쓰기)", n=0, err=float(np.mean(e0)), err_cal=float(np.mean(e0)),
                           acc=float(np.mean(a0)), acc_cal=float(np.mean(a0))))
print("breakdown", round(time.time() - t0, 1)); t0 = time.time()

# 5) 블록을 지날수록 오차 (보통 칩)
keys = ["emb"] + [f"b{l}.{k}" for l in range(M.NL) for k in ("attn", "ffn")]
td = {}; M.forward(P["std"], X, trace=td)
R["trace"] = {"keys": keys + ["out"]}
for lab, c in (("std", False), ("std_cal", True)):
    errs = []
    for s in SEEDS:
        ch = Chip(P["std"], NOMINAL, s)
        if c: ch.calibrate(XCAL)
        tr = {}; o = ch.run(X, trace=tr)
        errs.append([relerr(tr[k], td[k]) for k in keys] + [relerr(o, dig_out)])
    R["trace"][lab] = np.mean(errs, 0).tolist()
print("trace", round(time.time() - t0, 1))

# 6) MLP와 비교용 (같은 설정 기존 결과)
mlp = json.load(open(os.path.join(M.sim.OUT, "results.json")))
R["mlp"] = {"digital": mlp["digital_std"], "nominal": mlp["nominal_std"][0], "nominal_cal": mlp["nominal_std_cal"][0]}

# 7) 연산 비중 · 쓰기 비용 (해석적)
def macs(D, F, NLy, L, emb_in=8):
    static_tok = NLy * (4 * D * D + 2 * D * F)
    dyn_tok = NLy * 2 * L * D
    return static_tok, dyn_tok
Ls = [8, 64, 256, 1024, 4096, 16384, 65536]
R["ops"] = {"L": Ls,
            "ours": [macs(M.D, M.F, M.NL, L)[1] / sum(macs(M.D, M.F, M.NL, L)) for L in Ls],
            "gpt2s": [macs(768, 3072, 12, L)[1] / sum(macs(768, 3072, 12, L)) for L in Ls],
            "llm7b": [macs(4096, 11008 * 1.5, 32, L)[1] / sum(macs(4096, 11008 * 1.5, 32, L)) for L in Ls]}
static_cells = sum(2 * (M.get_lin(P["std"], n)["W"].shape[0] + 1) * M.get_lin(P["std"], n)["W"].shape[1] for n in M.LINEARS)
ch = Chip(P["std"], NOMINAL, 0, attn="analog"); ch.run(X[:1])
R["cost"] = dict(static_cells=static_cells, writes_per_inf=ch.writes, read_ns=30, write_us_per_row=1.0,
                 rows_per_inf=2 * M.NL * M.H * (M.DH + M.T), endurance=[1e6, 1e9])
json.dump(R, open(os.path.join(M.OUT, "results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("digital", "mlp", "cost")}, ensure_ascii=False))
for k, v in R["table"].items(): print(k, round(v[0] * 100, 1), round(v[1] * 100, 1))
for d in R["breakdown"]: print(d)
print(R["trace"])
