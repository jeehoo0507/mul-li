"""
작은 트랜스포머 (8×8 숫자 → 가로줄 8개를 토큰 8개로)
  embed: 8 → D, + 위치 임베딩
  블록 × L: x += Attn(LN(x)),  x += FFN(LN(x))
  최종 LN → 토큰 평균 → head: D → 10
학습은 JAX(자동미분), 추론·회로 시뮬레이션은 numpy로 같은 구조를 다시 구현한다.
"""
import os, sys, json, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import sim  # noqa: E402  (데이터·스타일 공유)

D, H, F, NL, T = 32, 2, 64, 2, 8          # 차원, 헤드, FFN, 층 수, 토큰 수
DH = D // H
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def tokens(x):                              # (N, 64) → (N, 8, 8)
    return np.asarray(x).reshape(len(x), T, 8)


# ---------------- 파라미터 ----------------
def init(seed):
    r = np.random.default_rng(seed)
    lin = lambda a, b: {"W": r.normal(0, np.sqrt(1 / a), (a, b)), "b": np.zeros(b)}
    p = {"emb": lin(8, D), "pos": r.normal(0, 0.02, (T, D)), "blocks": [], "lnf": {"g": np.ones(D), "b": np.zeros(D)},
         "head": lin(D, 10)}
    for _ in range(NL):
        p["blocks"].append({"ln1": {"g": np.ones(D), "b": np.zeros(D)}, "q": lin(D, D), "k": lin(D, D), "v": lin(D, D),
                            "o": lin(D, D), "ln2": {"g": np.ones(D), "b": np.zeros(D)}, "f1": lin(D, F), "f2": lin(F, D)})
    return p


LINEARS = ["emb"] + [f"b{l}.{n}" for l in range(NL) for n in ("q", "k", "v", "o", "f1", "f2")] + ["head"]


def get_lin(p, name):
    if name in ("emb", "head"):
        return p[name]
    l, n = name[1:].split(".")
    return p["blocks"][int(l)][n]


# ---------------- numpy 순전파 (선형층·attention을 갈아끼울 수 있게) ----------------
def layernorm(x, ln):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * ln["g"] + ln["b"]


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def dig_linear(p):
    def f(name, x):
        L = get_lin(p, name)
        return x @ L["W"] + L["b"]
    return f


def dig_attn(q, k, v, layer, head):
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(DH)
    return softmax(s) @ v


def forward(p, x, linear=None, attn=None, trace=None):
    """linear(name, x2d) → y2d,  attn(q, k, v, layer, head) → out.  trace: 블록별 출력 기록용 dict"""
    linear = linear or dig_linear(p)
    attn = attn or dig_attn
    N = len(x)
    t = tokens(x)

    def lin(name, h):                       # (N, T, a) → (N, T, b)
        y = linear(name, h.reshape(-1, h.shape[-1]))
        return y.reshape(h.shape[0], h.shape[1], -1)

    h = lin("emb", t) + p["pos"]
    if trace is not None: trace["emb"] = h.copy()
    for l, B in enumerate(p["blocks"]):
        a = layernorm(h, B["ln1"])
        q, k, v = lin(f"b{l}.q", a), lin(f"b{l}.k", a), lin(f"b{l}.v", a)
        heads = []
        for hd in range(H):
            sl = slice(hd * DH, (hd + 1) * DH)
            heads.append(attn(q[..., sl], k[..., sl], v[..., sl], l, hd))
        o = lin(f"b{l}.o", np.concatenate(heads, -1))
        h = h + o
        if trace is not None: trace[f"b{l}.attn"] = h.copy()
        a = layernorm(h, B["ln2"])
        f = lin(f"b{l}.f2", np.maximum(lin(f"b{l}.f1", a), 0))
        h = h + f
        if trace is not None: trace[f"b{l}.ffn"] = h.copy()
    h = layernorm(h, p["lnf"]).mean(1)
    return linear("head", h)


def to_np(p):
    if isinstance(p, dict):
        return {k: to_np(v) for k, v in p.items()}
    if isinstance(p, list):
        return [to_np(v) for v in p]
    return np.asarray(p, dtype=np.float64)


def save(p, name):
    pickle.dump(to_np(p), open(os.path.join(OUT, name), "wb"))


def load(name):
    return pickle.load(open(os.path.join(OUT, name), "rb"))
