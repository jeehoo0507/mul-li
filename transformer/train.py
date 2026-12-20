"""JAX로 작은 트랜스포머 학습 (일반 / 하드웨어 인식: 선형층 가중치에 곱셈형 잡음 15%)"""
import json, os, time
import numpy as np
import jax, jax.numpy as jnp
from model import D, H, F, NL, T, DH, OUT, init, save, to_np
import sim

Xtr, ytr, Xte, yte = sim.Xtr, sim.ytr, sim.Xte, sim.yte


def ln(x, p):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * p["g"] + p["b"]


def noisy(L, key, nz):
    if nz == 0: return L["W"], L["b"]
    k1, k2 = jax.random.split(key)
    return L["W"] * (1 + nz * jax.random.normal(k1, L["W"].shape)), L["b"] * (1 + nz * jax.random.normal(k2, L["b"].shape))


def fwd(p, x, key, nz):
    keys = iter(jax.random.split(key, 64))
    def lin(L, h):
        W, b = noisy(L, next(keys), nz); return h @ W + b
    h = lin(p["emb"], x.reshape(-1, T, 8)) + p["pos"]
    for B in p["blocks"]:
        a = ln(h, B["ln1"])
        q, k, v = lin(B["q"], a), lin(B["k"], a), lin(B["v"], a)
        sh = lambda z: z.reshape(z.shape[0], T, H, DH).transpose(0, 2, 1, 3)
        s = sh(q) @ sh(k).transpose(0, 1, 3, 2) / np.sqrt(DH)
        o = (jax.nn.softmax(s, -1) @ sh(v)).transpose(0, 2, 1, 3).reshape(-1, T, D)
        h = h + lin(B["o"], o)
        a = ln(h, B["ln2"])
        h = h + lin(B["f2"], jax.nn.relu(lin(B["f1"], a)))
    h = ln(h, p["lnf"]).mean(1)
    return lin(p["head"], h)


def train(seed=0, nz=0.0, epochs=150, lr=3e-3, bs=64, wd=1e-4):
    p = jax.tree_util.tree_map(jnp.asarray, init(seed))
    def loss(p, x, y, key):
        z = fwd(p, x, key, nz)
        return -jnp.mean(jax.nn.log_softmax(z)[jnp.arange(len(y)), y])
    @jax.jit
    def step(p, m, v, t, x, y, key):
        g = jax.grad(loss)(p, x, y, key)
        lrt = lr * 0.5 * (1 + jnp.cos(jnp.pi * t / total))
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree_util.tree_map(lambda w, a, b: w - lrt * ((a / (1 - 0.9 ** (t + 1))) / (jnp.sqrt(b / (1 - 0.999 ** (t + 1))) + 1e-8) + wd * w), p, m, v)
        return p, m, v
    m = jax.tree_util.tree_map(jnp.zeros_like, p); v = jax.tree_util.tree_map(jnp.zeros_like, p)
    rng = np.random.default_rng(seed); key = jax.random.PRNGKey(seed + 7)
    n = len(Xtr); total = epochs * int(np.ceil(n / bs)); t = 0
    Xj, yj = jnp.asarray(Xtr), jnp.asarray(ytr)
    log = []
    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n - bs + 1, bs):
            bi = idx[s:s + bs]; key, k = jax.random.split(key)
            p, m, v = step(p, m, v, t, Xj[bi], yj[bi], k); t += 1
        if ep % 10 == 9 or ep == epochs - 1:
            acc = float((np.asarray(fwd(p, jnp.asarray(Xte), key, 0.0)).argmax(1) == yte).mean())
            log.append((ep + 1, acc))
    return to_np(p), log


if __name__ == "__main__":
    res = {}
    for name, nz in (("std", 0.0), ("hwa", 0.15)):
        t0 = time.time()
        p, log = train(0, nz)
        save(p, f"params_{name}.pkl")
        res[name] = {"log": log, "acc": log[-1][1], "sec": time.time() - t0}
        print(name, log[-3:], round(time.time() - t0, 1), "s")
    json.dump(res, open(os.path.join(OUT, "train_log.json"), "w"), indent=1)
