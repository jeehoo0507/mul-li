"""
트랜스포머 크로스바 칩 시뮬레이션
- 정적 블록(임베딩, Q·K·V·출력 투영, FFN, head): 가중치를 G+/G- 크로스바에 한 번 써둠 (MLP 실험과 같은 물리 모델)
  LayerNorm 출력은 음수도 있으므로 입력 전압을 ±Vread 양극성으로 건다.
- attention:
    'digital' : Q·Kᵀ, softmax, ×V 를 디지털로 (하이브리드)
    'analog'  : 입력마다 Kᵀ와 V를 크로스바에 새로 써서 계산 (쓰기 편차·단계·IR·ADC 적용), softmax만 디지털
                새로 쓴 값은 칩마다 고정된 값이 아니라서 열별 보정을 적용할 수 없다.
- LayerNorm, softmax, 잔차 덧셈, 토큰 평균은 디지털.
"""
import numpy as np
import model as M
from sim import NOMINAL, KB

IDEAL = dict(NOMINAL, levels=None, sigma=0.0, beta=0.0, dac=None, adc=None, read=0.0, T=0.0)


def _lvl(a, L):
    return a if L is None else np.round(a * (L - 1)) / (L - 1)


class XBar:
    """W(nin×nout) + b 를 G+/G- 차동 크로스바로. x_abs: 입력 크기 범위, fs_cal: ADC 풀스케일 계산용 입력"""
    def __init__(self, W, b, cfg, rng, xmax, fs_inputs=None, sigma=None, auto_fs=False):
        self.cfg, self.rng = cfg, rng
        Gmax, Gmin, L = cfg["Gmax"], cfg["Gmin"], cfg["levels"]
        self.xmax = xmax
        Wa = np.vstack([W, (b if b is not None else np.zeros(W.shape[1]))[None, :] / xmax])
        self.wmax = max(float(np.abs(Wa).max()), 1e-12)
        self.Gp_t = Gmin + (Gmax - Gmin) * _lvl(np.clip(Wa, 0, None) / self.wmax, L)
        self.Gn_t = Gmin + (Gmax - Gmin) * _lvl(np.clip(-Wa, 0, None) / self.wmax, L)
        s = cfg["sigma"] if sigma is None else sigma
        self.Gp = np.clip(self.Gp_t * (1 + s * rng.standard_normal(Wa.shape)), 0, None)
        self.Gn = np.clip(self.Gn_t * (1 + s * rng.standard_normal(Wa.shape)), 0, None)
        Nin, Nout = Wa.shape
        i, j = np.arange(Nin)[:, None], np.arange(Nout)[None, :]
        self.A = 1 - cfg["beta"] * 0.5 * ((j + 1) / Nout + (Nin - i) / Nin)
        self.k = (Gmax - Gmin) / self.wmax
        self.s_in = cfg["Vread"] / xmax
        self.cal = None
        self.auto_fs = auto_fs
        if fs_inputs is not None:
            Iid = self._ideal_I(fs_inputs)
            self.FS = 1.2 * max(float(np.abs(Iid).max()), 1e-15)

    def _V(self, h):
        c, Vr = self.cfg, self.cfg["Vread"]
        V = np.clip(np.hstack([h, np.full((len(h), 1), self.xmax)]) * self.s_in, -Vr, Vr)
        if c["dac"]:
            q = 2 ** (c["dac"] - 1) - 1
            V = np.round(V / Vr * q) / q * Vr
        return V

    def _ideal_I(self, h):
        V = np.clip(np.hstack([h, np.full((len(h), 1), self.xmax)]) * self.s_in, -self.cfg["Vread"], self.cfg["Vread"])
        return V @ (self.Gp_t - self.Gn_t)

    def __call__(self, h):
        c = self.cfg
        V = self._V(h)
        Ip, In = V @ (self.Gp * self.A), V @ (self.Gn * self.A)
        if c["T"] > 0:
            tn = np.sqrt(4 * KB * c["T"] * c["B"])
            Ip = Ip + tn * np.sqrt(self.Gp.sum(0)) * self.rng.standard_normal(Ip.shape)
            In = In + tn * np.sqrt(self.Gn.sum(0)) * self.rng.standard_normal(In.shape)
        I = Ip - In
        FS = 1.2 * max(float(np.abs(I).max()), 1e-15) if self.auto_fs else self.FS
        if c["read"] > 0:
            I = I + c["read"] * FS * self.rng.standard_normal(I.shape)
        if c["adc"]:
            q = FS / (2 ** (c["adc"] - 1))
            I = np.clip(np.round(I / q) * q, -FS, FS)
        z = I / (self.k * self.s_in)
        if self.cal is not None:
            z = z * self.cal[0] + self.cal[1]
        return z


class Chip:
    def __init__(self, p, cfg, seed=0, attn="digital", write_sigma=None, write_levels="same", calib=None,
                 static_cfg=None):
        """static_cfg: 정적 크로스바에만 다른 설정을 줄 때 (블록별 분해 실험용)"""
        self.p, self.cfg, self.attn_mode = p, cfg, attn
        self.rng = np.random.default_rng(seed)
        self.write_sigma = cfg["sigma"] if write_sigma is None else write_sigma
        self.write_levels = cfg["levels"] if write_levels == "same" else write_levels
        calib = M.sim.Xtr[:200] if calib is None else calib
        # 범위 측정: 디지털 순전파로 각 선형층 입력과 attention 내부 값의 범위를 잰다
        ins = {}
        def rec(name, x):
            ins.setdefault(name, []).append(x)
            return M.dig_linear(p)(name, x)
        qkv = {"q": [], "k": [], "pr": []}
        def rec_attn(q, k, v, l, hd):
            qkv["q"].append(np.abs(q).max()); qkv["k"].append(np.abs(k).max())
            out = M.dig_attn(q, k, v, l, hd)
            return out
        M.forward(p, calib, linear=rec, attn=rec_attn)
        self.qmax, self.kmax = 1.2 * max(qkv["q"]), 1.2 * max(qkv["k"])
        self.xb = {}
        for name in M.LINEARS:
            L = M.get_lin(p, name)
            xin = np.vstack(ins[name])
            c = static_cfg.get(name, cfg) if static_cfg else cfg
            self.xb[name] = XBar(L["W"], L["b"], c, self.rng, 1.2 * float(np.abs(xin).max()), fs_inputs=xin)
        self.writes = 0          # 이번 추론에서 새로 쓴 소자 수 (attention 아날로그 모드)

    # --- 정적 선형층 ---
    def linear(self, name, x):
        return self.xb[name](x)

    # --- attention ---
    def attn(self, q, k, v, l, hd):
        if self.attn_mode == "digital":
            return M.dig_attn(q, k, v, l, hd)
        c = dict(self.cfg, levels=self.write_levels)
        N = len(q)
        out = np.zeros_like(q)
        for n in range(N):
            # 점수: 입력 Q(토큰 8개)를 전압으로, Kᵀ(DH×8)를 새로 쓴 크로스바
            xs = XBar(k[n].T, None, c, self.rng, self.qmax, sigma=self.write_sigma, auto_fs=True)
            s = xs(q[n]) / np.sqrt(M.DH)
            a = M.softmax(s)                                   # softmax는 디지털
            xv = XBar(v[n], None, c, self.rng, 1.0, sigma=self.write_sigma, auto_fs=True)
            out[n] = xv(a)
            self.writes += 2 * (k[n].size + v[n].size)        # G+, G- 두 배열
        return out

    def run(self, x, trace=None):
        self.writes = 0
        return M.forward(self.p, x, linear=self.linear, attn=self.attn, trace=trace)

    # --- 열별 보정 (정적 크로스바만) ---
    def calibrate(self, xcal):
        p = self.p
        for xb in self.xb.values():
            xb.cal = None
        done = set()
        def lin(name, x):
            xb = self.xb[name]
            z = xb(x)
            if name not in done:
                L = M.get_lin(p, name)
                tgt = x @ L["W"] + L["b"]
                g, o = np.ones(z.shape[1]), np.zeros(z.shape[1])
                for j in range(z.shape[1]):
                    A = np.vstack([z[:, j], np.ones(len(z))]).T
                    g[j], o[j] = np.linalg.lstsq(A, tgt[:, j], rcond=None)[0]
                xb.cal = (g, o); done.add(name)
                z = z * g + o
            return z
        M.forward(p, xcal, linear=lin, attn=self.attn)
        return self


def acc(p, cfg, seeds, cal=False, x=None, y=None, **kw):
    x = M.sim.Xte if x is None else x
    y = M.sim.yte if y is None else y
    r = []
    for s in seeds:
        ch = Chip(p, cfg, s, **kw)
        if cal: ch.calibrate(M.sim.Xtr[:200])
        r.append(float((ch.run(x).argmax(1) == y).mean()))
    return float(np.mean(r)), float(np.std(r))
