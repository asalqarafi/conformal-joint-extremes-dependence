"""Independent check of the computable claims printed in the manuscript.

Closed forms are recomputed from scratch (fundamental matrices, the two-state gap profile, the tail limits,
the Gaussian AR(1) boundary sums); the exact dynamic programme for ordered supports is checked against
brute-force enumeration of all hidden paths in exact rational arithmetic; every number quoted in the text
or in a table is compared with the stored result files in results/. Also checks the abstract, keywords,
figures, references and the absence of internal terms. Prints one line per check and ALL OK at the end
(exit code 1 otherwise). Usage: python code/verify_paper.py
"""
import glob, hashlib, itertools, json, os, re, sys
from fractions import Fraction as Fr
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAN = os.path.join(ROOT, "manuscript"); RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name} {extra}")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def r4(x, d=4):
    return f"{x:.{d}f}"


main = open(os.path.join(MAN, "main.tex")).read()
order = re.findall(r"\\input\{sections/(\w+)\}", main)
tex = {n: open(os.path.join(MAN, "sections", n + ".tex")).read() for n in order}
full = main
for n in order:
    full = full.replace("\\input{sections/%s}" % n, tex[n])
flat = " ".join(full.split())


def says(*snips):
    return all(s in flat for s in snips)


# ---------------------------------------------------------------- front matter
ab = re.search(r"\\abstract\{(.*?)\}\n\\keyword", main, re.S).group(1)
nw = len(re.sub(r"\$[^$]*\$", "X", ab).split())
report("abstract has at most 200 words and no citation", nw <= 200 and "\\cite" not in ab, f"({nw} words)")
kw = re.search(r"\\keyword\{(.*?)\}", main).group(1).split(";")
report("3 to 10 keywords", 3 <= len(kw) <= 10, f"({len(kw)})")
report("MSC 2020 codes present", bool(re.search(r"\\MSC\{(\d\d[A-Z]\d\d; )+\d\d[A-Z]\d\d\}", main)))
report("no unfilled placeholder", not re.search(r"[A-Z]{2,}(-[A-Z]{2,})*-NUMBERS|[A-Z]{3,}-[A-Z]{3,}|TITLE\}|ABSTRACT\}", full))

# ---------------------------------------------------------------- closed forms
C = np.roll(np.eye(3), 1, axis=1)
okc = True
for e in (0.1, 0.5, 0.8):
    T = e * np.eye(3) + (1 - e) * C; Pi = np.ones((3, 3)) / 3
    Z = np.linalg.inv(np.eye(3) - T + Pi) - np.eye(3); th = 1 / (1 - e)
    okc &= np.abs(Z - ((th - 2) * np.eye(3) + C + (1 - th) * C @ C) / 3).max() < 1e-12
    for w in (0.2, 0.7):
        wv = np.array([0.0, 0.0, 0.0]); wv[1] = w; wv[2] = 1.0       # middle state active: w_{a+1}=1, w_{a-1}=0
        a = 1
        sf = (Z[a] @ wv)
        Tr = T.T; Zr = np.linalg.inv(np.eye(3) - Tr + Pi) - np.eye(3)
        okc &= abs(sf - ((th - 2) * w + 1) / 3) < 1e-12 and abs(Zr[a] @ wv - ((th - 2) * w + 1 - th) / 3) < 1e-12
report("Prop. orientation: Z_T - I formula and Sigma_f, Sigma_b of the cycle", okc)
report("cycle with stay 1/2: Sigma_f = 1/3 = -Sigma_b", abs(((2 - 2) * 0.4 + 1) / 3 - 1 / 3) < 1e-15 and abs(((2 - 2) * 0.4 + 1 - 2) / 3 + 1 / 3) < 1e-15)
okt = True
for p, lim in ((0.9, 4.0), (0.99, 49.0)):
    T = np.array([[p, 1 - p], [1 - p, p]]); Pi = np.ones((2, 2)) / 2
    Z = np.linalg.inv(np.eye(2) - T + Pi) - np.eye(2); lam = 2 * p - 1
    okt &= abs(Z[1, 1] / 0.5 - lim) < 1e-9 and abs(lam / (1 - lam) - lim) < 1e-9
    okt &= np.allclose(np.linalg.matrix_power(T, 5) - Pi, lam ** 5 * (np.eye(2) - Pi))
report("tail limits (Z-I)_aa/pi_a = lambda/(1-lambda) = 4, 49; T^k - Pi = lambda^k (I - Pi)", okt)
TL = load("tail_limits.jsonl")
report("tail-limit runs: Sigma_f/alpha within 1e-10 of 4 and 49 at alpha = 1e-4",
       all(abs(r["Sf/a"] - r["limit"]) < 1e-10 for r in TL if r["alpha"] == 1e-4))
k = np.arange(1, 3000)
okar = True
for phi in (0.5, 0.9):
    for a in (0.3, 0.1, 0.01, 1e-4):
        q = norm.isf(a); pk = phi ** k
        c = norm.sf(q * np.sqrt((1 - pk) / (1 + pk))) - a
        okar &= (c[pk > 1e-8] > 0).all()
        # direct: P(S_k > q | S_0 = q) with S_k ~ N(phi^k q, 1 - phi^2k)
        okar &= np.allclose(c + a, norm.sf((q - pk * q) / np.sqrt(1 - pk ** 2)))
q = norm.isf(0.1); S1 = (norm.sf(q * np.sqrt((1 - 0.9 ** k) / (1 + 0.9 ** k))) - 0.1).sum() / 0.1
q = norm.isf(1e-4); S2 = (norm.sf(q * np.sqrt((1 - 0.9 ** k) / (1 + 0.9 ** k))) - 1e-4).sum() / 1e-4
report("Prop. AR(1): c_k > 0 and formula; phi=0.9 ratio 23.6 at 0.1 and > 5000 at 1e-4",
       okar and r4(S1, 1) == "23.6" and S2 > 5000 and says("it is $23.6$ at $\\alpha=0.1$", "above $5000$ at $\\alpha=10^{-4}$"),
       f"({S1:.2f}, {S2:.0f})")

# ---------------------------------------------------------------- exact DP against brute force (rational arithmetic)
from ordered_exact import exact_fraction, coefficients, stationary
TA = [[Fr("0.95"), Fr("0.04"), Fr("0.01")], [Fr("0.10"), Fr("0.80"), Fr("0.10")], [Fr("0.05"), Fr("0.25"), Fr("0.70")]]


def brute(T, n, l, g, indep=False):
    M = len(T)
    A = [[T[j][i] - (1 if i == j else 0) for j in range(M)] for i in range(M)]
    # stationary law by power iteration in exact arithmetic is slow; solve 3x3 with Cramer's rule
    import sympy
    Ms = sympy.Matrix([[sympy.Rational(x.numerator, x.denominator) for x in row] for row in T])
    pi_s = (Ms.T - sympy.eye(M)).nullspace()[0]; pi_s = pi_s / sum(pi_s)
    pi = [Fr(int(sympy.fraction(x)[0]), int(sympy.fraction(x)[1])) for x in pi_s]
    Tg = Ms ** g
    R = Fr(0)
    for path in itertools.product(range(M), repeat=n):
        pr = pi[path[0]]
        for a_, b_ in zip(path[:-1], path[1:]):
            pr *= T[a_][b_]
        for r in range(M):
            x = pi[r] if indep else Fr(int(sympy.fraction(Tg[path[-1], r])[0]), int(sympy.fraction(Tg[path[-1], r])[1]))
            N = [path.count(s) for s in range(M)]; N[r] += 1
            above = sum(N[s] for s in range(r + 1, M))
            R += pr * x * min(max(Fr(l - above, N[r]), Fr(0)), Fr(1))
    return R


okb = True
for n, g, ind in ((5, 1, False), (6, 2, False), (6, 1, True), (7, 3, False)):
    l = int(np.floor(0.2 * (n + 1))) or 1
    okb &= brute(TA, n, l, g, ind) == exact_fraction(TA, n, l, g, ind)
report("ordered-support DP equals brute-force path enumeration (exact rationals, n<=7)", okb)
kf, bs, kb = coefficients(np.array(TA, float), 1, 0.2, 1)
report("model A: pi = (0.6306, 0.2613, 0.1081), Sigma_f = 1.886, Sigma_b = 1.948",
       [r4(x) for x in stationary(np.array(TA, float))] == ["0.6306", "0.2613", "0.1081"] and r4(kf, 3) == "1.886" and r4(kb, 3) == "1.948"
       and says("$\\Sigma_f=1.886$ and $\\Sigma_b=1.948$"))

# ---------------------------------------------------------------- ordered model A and cycle numbers
A = load("ordered_A.jsonl")
fl = {}
for r in A:
    key = (r["n"], str(r["gap"]))
    fl.setdefault(key, {})[r["mode"]] = r
vals = [r4(fl[(n, "1")]["float"]["m_excess"], 3) for n in (40, 160, 320, 640, 1280)]
report("model A: m*excess 1.007, 1.703, 1.924, 1.979, 1.944", vals == ["1.007", "1.703", "1.924", "1.979", "1.944"]
       and says("$1.007$, $1.703$, $1.924$, $1.979$ and $1.944$"), str(vals))
adj = [r["float"]["m32_resid"] for (n, g), r in fl.items() if g == "1" and "float" in r]
report("model A: adjacent m^{3/2} remainder < 6 for every n, 2.08 at n = 1280",
       max(adj) < 6 and r4(fl[(1280, "1")]["float"]["m32_resid"], 2) == "2.08", f"(max {max(adj):.2f})")
both = [(r["fraction"]["R"], r["float"]["R"]) for r in fl.values() if "fraction" in r and "float" in r]
report("model A: exact rational and floating-point recursion agree to 1e-12", both and max(abs(a - b) for a, b in both) < 1e-12,
       f"({len(both)} pairs)")
cy = {r["n"]: r for r in load("ordered_cycle.jsonl") if r["gap"] == 1}
cr = {r["n"]: r for r in load("ordered_cycle_rev.jsonl") if r["gap"] == 1}
report("ordered cycle: m*excess 0.3340 and -0.3337 at n = 640", r4(cy[640]["m_excess"]) == "0.3340" and r4(cr[640]["m_excess"]) == "-0.3337"
       and says("$0.3340$ and $-0.3337$ at $n=640$"))

GG = load("ordered_A_growing_gap.jsonl")
report("model A, gaps 1, isqrt(m), m: m^{3/2} remainder below 6.6 for n <= 1280",
       len(GG) >= 12 and max(r["m32_resid"] for r in GG) < 6.6 and says("stays below $6.6$ for all $n\\le1280$"), f"(max {max(r['m32_resid'] for r in GG):.2f})")

# ---------------------------------------------------------------- hidden Markov grid
G = load("hmm_exact_grid.jsonl")


def g_(model, prm, a, n):
    return [r for r in G if r["model"] == model and r["prm"] == prm and r["alpha"] == a and r["n"] == n][0]


report("every exact run has total probability mass within 2e-8 of one", all(abs(1 - r["mass"]) < 2e-8 for r in G), f"({len(G)} runs)")
rows = re.findall(r"^(0\.99?) & (0\.0\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)\\\\", tex["numerics"], re.M)
okt = len(rows) == 5
for p, a, *v in rows:
    rs = [g_("msw", {"p": float(p)}, float(a), n) for n in (250, 1000, 4000, 8000)]
    okt &= [r4(r["n_excess_g1"]) for r in rs] + [r4(rs[0]["Sigma_f"])] == v
report("Table 1 (switching, n*excess and Sigma_f) matches the exact runs", okt, f"({len(rows)} rows)")
okq = all(abs(g_("msw", {"p": 0.9}, a, 8000)["n_excess_g1"] - g_("msw", {"p": 0.9}, a, 8000)["Sigma_f"]) <= 0.0003 + 5e-5 for a in (0.05, 0.01, 0.005))
okq &= [r4(g_("msw", {"p": 0.9}, a, 8000)["Sigma_f"] / a, 3) for a in (0.05, 0.01, 0.005)] == ["3.998", "4.000", "4.000"]
report("switching p=0.9: within 0.0003 of Sigma_f at n=8000; Sigma_f/alpha 3.998, 4.000, 4.000", okq)
v = [r4(g_("msw", {"p": 0.99}, 0.01, n)["n_excess_g1"], 3) for n in (1000, 4000, 8000, 32000)]
report("switching p=0.99, alpha=0.01: 0.629, 0.516, 0.502, 0.493 (n = 1000..32000)", v == ["0.629", "0.516", "0.502", "0.493"]
       and says("$0.629$, $0.516$, $0.502$ and $0.493$"), str(v))
dev = [abs(r["n_excess_g1"] / r["Sigma_f"] - 1) for r in G if r["model"] == "msw" and r["prm"] == {"p": 0.99} and r["alpha"] in (0.05, 0.01)
       and r["n"] in (250, 1000, 4000, 8000)]
report("Table 1 pre-asymptotic deviation at most 40%", max(dev) <= 0.40, f"(max {max(dev):.3f})")
r = g_("msw", {"p": 0.9}, 0.05, 8000); lam = 0.8
pred = [r["Sigma_f"] * (2 - lam ** (g - 1)) for g in (1, 2, 10, 100)]
ex = [r[f"n_excess_g{g}"] for g in (1, 2, 10, 100)]
report("gap profile p=0.9: exact 0.2002, 0.2403, 0.3738, 0.4007 vs 0.1999, 0.2399, 0.3730, 0.3998; ratio 1.87",
       [r4(x) for x in ex] == ["0.2002", "0.2403", "0.3738", "0.4007"] and [r4(x) for x in pred] == ["0.1999", "0.2399", "0.3730", "0.3998"]
       and r4(ex[2] / ex[0], 2) == "1.87")
cf = g_("cyc", {"eps": 0.8, "mu": [0, 0, 0], "sig": [1, 2, 4]}, 0.05, 8000)
cb = g_("cyc", {"eps": 0.8, "mu": [0, 0, 0], "sig": [1, 2, 4], "reverse": 1}, 0.05, 8000)
report("overlapping cycle: Sigma 0.1262 / 0.1047, exact 0.1259 / 0.1043, sum 0.2309, independent 0.2303, g=5 above independent",
       r4(cf["Sigma_f"]) == "0.1262" and r4(cf["Sigma_b"]) == "0.1047" and r4(cb["Sigma_f"]) == "0.1047"
       and r4(cf["n_excess_g1"]) == "0.1259" and r4(cb["n_excess_g1"]) == "0.1043" and r4(cf["Sigma_f"] + cf["Sigma_b"]) == "0.2309"
       and r4(cf["n_excess_ind"]) == "0.2303" and r4(cb["n_excess_ind"]) == "0.2303" and cf["n_excess_g5"] > cf["n_excess_ind"])
r = g_("msw", {"p": 0.99}, 0.05, 2000)
mc = {m["gap"]: m["res"]["0.05"] for m in load("var_gap_mc.jsonl") if "p" in m["prm"]}
report("exact vs simulation (switching p=0.99, n=2000): 0.05132, 0.05275; simulated 0.0511, 0.0533 (se 0.0005)",
       r4(r["fail_g1"], 5) == "0.05132" and r4(r["fail_ind"], 5) == "0.05275" and r4(mc[1]["miscov"]) == "0.0511"
       and r4(mc[500]["miscov"]) == "0.0533" and abs(mc[1]["miscov"] - r["fail_g1"]) < 2 * mc[1]["se"]
       and abs(mc[500]["miscov"] - r["fail_ind"]) < 2 * mc[500]["se"])

# ---------------------------------------------------------------- Gaussian VAR(1)
V = {m["gap"]: m for m in load("var_gap_mc.jsonl") if m["prm"].get("phi") == 0.99}
P = {r["alpha"]: r for r in load("var_gap_prediction.jsonl")}
gaps = [1, 20, 100, 500, 3000]
sim = [r4(V[g]["res"]["0.05"]["miscov"]) for g in gaps]
prd = [r4(P[0.05][f"n2000_g{g}"]["pred_fail"]) for g in gaps]
report("VAR alpha=0.05 simulated 0.0615 .. 0.0738 and predicted 0.0606 .. 0.0721",
       sim == ["0.0615", "0.0632", "0.0696", "0.0742", "0.0738"] and prd == ["0.0606", "0.0635", "0.0690", "0.0721", "0.0721"]
       and max(V[g]["res"]["0.05"]["se"] for g in gaps) <= 0.0006, f"{sim} {prd}")
okv = all(abs(V[g]["res"][a]["miscov"] - P[float(a)][f"n2000_g{g}"]["pred_fail"]) < 3 * V[g]["res"][a]["se"] + 0.0008
          for a in ("0.01", "0.005") for g in (1, 20))
okv &= all(0.0015 < V[g]["res"][a]["miscov"] - P[float(a)][f"n2000_g{g}"]["pred_fail"] < 0.0035 for a in ("0.01", "0.005") for g in (100, 500, 3000))
report("VAR alpha=0.01, 0.005: accurate for g<=20, about 0.002 too low for g>=100", okv)
rat = [V[500]["res"][a]["miscov"] / float(a) for a in ("0.05", "0.01", "0.005")]
report("VAR gap 500: 1.5, 2.8, 4.2 times nominal", [r4(x, 1) for x in rat] == ["1.5", "2.8", "4.2"], str([round(x, 2) for x in rat]))

# ---------------------------------------------------------------- first-difference lemma
FD = load("first_differences.jsonl")
base = sorted([r for r in FD if r["p"] == 0.9 and r["alpha"] == 0.05 and r.get("shift", 0.0) == 0.0], key=lambda r: r["m"])
seq = [r4(r["m2_err_s1r1"], 3) for r in base]
report("lemma numerics: m^2 error 1.270 -> 1.218 (p=0.9, alpha=0.05)", seq[0] == "1.270" and seq[-1] == "1.218", str(seq))
mom = {r["m"]: r for r in base}
okm = (sorted(mom) == [100, 200, 400, 800, 1600, 3200]
       and [r4(mom[m]["m_M0_s1"], 2) for m in (100, 3200)] == ["-1.98", "-2.00"]
       and [r4(mom[m]["m_M1_s1"], 2) for m in (100, 3200)] == ["16.86", "16.96"]
       and [r4(mom[m]["m_M2_s1"], 1) for m in (100, 3200)] == ["49.3", "45.7"])
report("lemma numerics: m(M0-1) = -1.98,-2.00; m M1 = 16.86,16.96; m M2 = 49.3,45.7", okm)
def fd(a, sh, m): return [r for r in FD if r["p"] == 0.9 and r["alpha"] == a and r["shift"] == sh and r["m"] == m][0]["m2_err_s1r1"]
same = all(abs(r["m2_err_s1r1"] - [q for q in FD if q["p"] == 0.99 and q["alpha"] == r["alpha"] and q["shift"] == r["shift"] and q["m"] == r["m"]][0]["m2_err_s1r1"]) < 1e-9
           for r in FD if r["p"] == 0.9)
sh5 = [fd(0.05, s_, 3200) for s_ in (1.0, -1.0, 2.0)]; sh1 = [fd(0.01, s_, 3200) for s_ in (1.0, -1.0, 2.0)]
others = max(abs(r[k]) for r in FD if r["m"] == 3200 for k in ("m2_err_s0r0", "m2_err_s0r1", "m2_err_s1r0"))
report("lemma numerics: shifted and alpha=0.01 values; p=0.9 and 0.99 identical",
       same and r4(fd(0.05, 2.0, 100), 2) == "8.12" and r4(min(sh5), 2) == "1.09" and r4(max(sh5), 2) == "1.53"
       and r4(fd(0.01, 0.0, 3200), 3) == "0.240" and r4(min(sh1), 2) == "0.22" and r4(max(sh1), 2) == "0.30" and others < 0.1218,
       f"(others {others:.3f})")

# ---------------------------------------------------------------- application
D = json.load(open(os.path.join(RES, "app_heat.json")))
rows = D["rows"]
report("application: 31412 days, lag-one 0.58/0.53, contemporaneous 0.81",
       D["days"] == 31412 and [r4(x, 2) for x in D["lag1_corr"]] == ["0.58", "0.53"] and r4(D["contemp_corr"], 2) == "0.81")
lv = D["levels"]
report("application: Sigma_f 1.02, 1.27, 0.84 and Sigma_b 0.52, 1.12, 0.70",
       [r4(lv[a]["Sigma_f"], 2) for a in ("0.1", "0.05", "0.02")] == ["1.02", "1.27", "0.84"]
       and [r4(lv[a]["Sigma_b"], 2) for a in ("0.1", "0.05", "0.02")] == ["0.52", "1.12", "0.70"])
c5, b5 = lv["0.05"]["c"], lv["0.05"]["b"]
report("application: lag-one 0.21 / 0.17, below 0.05 by lag 5, within [-0.01, 0.035] up to 30",
       r4(c5[0], 2) == "0.21" and r4(b5[0], 2) == "0.17" and max(c5[4:30] + b5[4:30]) < 0.05
       and min(c5[5:30] + b5[5:30]) >= -0.01 and max(c5[5:30] + b5[5:30]) <= 0.035)
report("application: 16712 to 16801 origins", min(r["origins"] for r in rows) == 16712 and max(r["origins"] for r in rows) == 16801)
report("application: split conformal above p_m in 36/36 configurations", len(rows) == 36 and all(r["miss"] > r["first_order"] for r in rows))
by = {(r["alpha"], r["n"], r["gap"]): r for r in rows}
report("application: g=90 above g=1 in all 9 (n, alpha)", all(by[(a, n, 90)]["miss"] > by[(a, n, 1)]["miss"] for a in (0.1, 0.05, 0.02) for n in (90, 180, 365)))
okp = [r4(100 * by[(0.05, 180, g)]["miss"], 2) for g in (1, 7, 30, 90)] == ["5.49", "5.73", "5.82", "6.10"]
okp &= r4(100 * by[(0.05, 90, 1)]["pred_second_order"], 2) == "5.80" and r4(100 * by[(0.05, 365, 1)]["pred_second_order"], 2) == "5.27"
report("application: n=180 alpha=0.05 miss 5.49..6.10; predictions 5.80 and 5.27", okp)
c1 = [by[(0.1, n, g)]["miss_adj"] for n in (180, 365) for g in (1, 7, 30, 90)]
c2 = [by[(0.05, n, g)]["miss_adj"] for n in (180, 365) for g in (1, 7, 30, 90)]
c3 = [by[(0.05, 90, g)]["miss_adj"] for g in (1, 7, 30, 90)]
z = [abs(by[(0.05, n, g)]["miss_adj"] - 0.05) / by[(0.05, n, g)]["se_adj"] for n in (180, 365) for g in (1, 7, 30, 90)]
report("application: corrected 9.87-10.13 % (alpha 0.1), 4.71-4.89 % (alpha 0.05, within 1.1 se), 4.13-4.36 % at n=90",
       [r4(100 * min(c1), 2), r4(100 * max(c1), 2)] == ["9.87", "10.13"] and [r4(100 * min(c2), 2), r4(100 * max(c2), 2)] == ["4.71", "4.89"]
       and [r4(100 * min(c3), 2), r4(100 * max(c3), 2)] == ["4.13", "4.36"] and max(z) < 1.15, f"(max z {max(z):.2f})")
na = [g for g in (1, 7, 30, 90) if 0.02 * 91 - by[(0.02, 90, g)]["coef"] < 1]
report("application: alpha=0.02, n=90 not applicable for every gap (alpha m = 1.82)", na == [1, 7, 30, 90] and r4(0.02 * 91, 2) == "1.82")
trows = re.findall(r"^(0\.\d+) & (\d+) & ([\d.]+) & ([\d.]+) \(([\d.]+)\) & ([\d.]+|--)(?: \(([\d.]+)\))? & ([\d.]+) \(([\d.]+)\) & ([\d.]+|--)(?: \(([\d.]+)\))?\\\\",
                   tex["application"], re.M)
okt = len(trows) == 9
for t in trows:
    a, n = float(t[0]), int(t[1]); r1, r9 = by[(a, n, 1)], by[(a, n, 90)]
    want = [r4(100 * r1["first_order"], 2), r4(100 * r1["miss"], 2), r4(100 * r1["se"], 2)]
    want += ["--", ""] if t[5] == "--" else [r4(100 * r1["miss_adj"], 2), r4(100 * r1["se_adj"], 2)]
    want += [r4(100 * r9["miss"], 2), r4(100 * r9["se"], 2)]
    want += ["--", ""] if t[9] == "--" else [r4(100 * r9["miss_adj"], 2), r4(100 * r9["se_adj"], 2)]
    okt &= list(t[2:]) == want
report("Table 2 (heat) matches the stored evaluation", okt, f"({len(trows)} rows)")

# ---------------------------------------------------------------- corrected rule (exact and Monte Carlo)
for nm, lab in (("corrected_exact_cycle.jsonl", "cycle"), ("corrected_exact_cycle_rev.jsonl", "reversed cycle")):
    p = os.path.join(RES, nm)
    if os.path.exists(p):
        R = load(nm)
        okr = all(abs(r["R_adj"] - 0.45) < abs(r["R"] - 0.45) for r in R)
        report(f"corrected rule ({lab}): exact error below split conformal in every case", okr, f"({len(R)} cases)")

CE = load("corrected_exact_cycle.jsonl") + load("corrected_exact_cycle_rev.jsonl")
pl = [r["m_plain_err"] for r in CE]; ad = [abs(r["m_adj_err"]) for r in CE]
halv = True
for f in ("corrected_exact_cycle.jsonl", "corrected_exact_cycle_rev.jsonl"):
    R = load(f)
    for g in {str(r["gap"]) for r in R}:
        rs = sorted([r for r in R if str(r["gap"]) == g], key=lambda r: r["m"])
        rs = [r for r in rs if r["n"] >= 320]
        halv &= all(0.45 < abs(b["m_adj_err"]) / abs(a_["m_adj_err"]) < 0.55 for a_, b in zip(rs[:-1], rs[1:]))
report("corrected exact: plain m(R-alpha) in [-0.79, -0.11]; corrected m|R-alpha| <= 0.0026, halving from n = 320",
       len(CE) == 32 and -0.79 <= min(pl) and max(pl) <= -0.11 and max(ad) <= 0.0026 and halv
       and says("between $-0.79$ and $-0.11$", "at most $0.0026$"), f"({min(pl):.3f}, {max(pl):.3f}, {max(ad):.4f})")

CM = load("corrected_mc.jsonl")
def cm(model, key, val, n, a):
    return [r for r in CM if r["model"] == model and r["prm"].get(key) == val and r["n"] == n and r["alpha"] == a][0]
ns = (250, 500, 1000, 2000)
v9p = [r4(cm("var1", "phi", 0.9, n, 0.05)["miss_plain"]) for n in ns]; v9c = [r4(cm("var1", "phi", 0.9, n, 0.05)["miss_corr"]) for n in ns]
swp = [r4(cm("msw", "p", 0.99, n, 0.05)["miss_plain"]) for n in ns]; swc = [r4(cm("msw", "p", 0.99, n, 0.05)["miss_corr"]) for n in ns]
sw1 = [r4(cm("msw", "p", 0.99, n, 0.1)["miss_corr"]) for n in ns]
v99 = [(r4(cm("var1", "phi", 0.99, n, 0.05)["miss_corr"]), r4(cm("var1", "phi", 0.99, n, 0.05)["miss_plain"])) for n in (1000, 2000)]
na = (0.05 * 251 < cm("var1", "phi", 0.99, 250, 0.05)["sigma_hat_mean"] and r4(cm("var1", "phi", 0.99, 500, 0.05)["sigma_hat_mean"], 1) == "23.9"
      and all(4.5 < cm("var1", "phi", 0.99, n, 0.05)["sigma_hat_sd"] < 5.5 for n in ns) and all(23 < cm("var1", "phi", 0.99, n, 0.05)["sigma_hat_mean"] < 25 for n in ns))
red = [r4(100 * (0.05 - cm("var1", "phi", 0.99, n, 0.05)["miss_corr"]), 2) for n in (1000, 2000)] == ["0.58", "0.15"] and [r4(100 * (cm("var1", "phi", 0.99, n, 0.05)["miss_plain"] - 0.05), 2) for n in (1000, 2000)] == ["2.10", "1.06"]
iid = [r4(cm("var1", "phi", 0.0, 2000, 0.05)[k]) for k in ("miss_plain", "miss_corr")] + [r4(r["miss_plain"]) for r in load("iid_recheck.jsonl")]
report("corrected MC numbers in the text",
       v9p == ["0.0558", "0.0536", "0.0519", "0.0515"] and v9c == ["0.0494", "0.0494", "0.0500", "0.0505"]
       and swp[0] == "0.0563" and swp[-1] == "0.0512" and swc[0] == "0.0485" and all("0.0499" <= x <= "0.0501" for x in swc[1:])
       and r4(cm("msw", "p", 0.99, 250, 0.1)["miss_plain"]) == "0.1090" and sw1 == ["0.0917", "0.0972", "0.0996", "0.0999"]
       and v99 == [("0.0442", "0.0710"), ("0.0485", "0.0606")] and na and red and iid == ["0.0510", "0.0511", "0.0500", "0.0497"]
       and says("$0.0442$ and $0.0485$ against $0.0710$ and $0.0606$"), f"{swc} {sw1} {v99} {iid}")

# ---------------------------------------------------------------- files, figures, references, hygiene
inc = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{figures/([^}]+)\.pdf\}", full)
scripts = {os.path.basename(p)[:-3].replace("fig_", "fig").replace("_", "", 1) for p in glob.glob(os.path.join(HERE, "figures", "fig_*.py"))}
okf = len(inc) >= 8 and all(os.path.exists(os.path.join(MAN, "figures", f + e)) for f in inc for e in (".pdf", ".png"))
okf &= all(f[:5] in {s[:5] for s in scripts} for f in inc) and os.path.exists(os.path.join(HERE, "figures", "make_figures.sh"))
labs = set(re.findall(r"\\label\{(fig:[^}]+)\}", full)); refs = set(re.findall(r"\\ref\{(fig:[^}]+)\}", full))
report("at least 8 figures, PDF + PNG + script each, every figure referenced in the text", okf and labs <= refs, f"({len(inc)} figures)")
bib = open(os.path.join(MAN, "references.bib")).read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib)); cites = set(k.strip() for c in re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", full) for k in c.split(","))
entries = re.findall(r"@\w+\{[^@]+", bib)
report("all citations defined, all entries cited, every entry has a DOI or arXiv id",
       cites == keys and all(re.search(r"doi\s*=|arXiv:\d{4}\.\d{5}", e) for e in entries), f"({len(keys)} entries)")
allref = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", full)); alllab = set(re.findall(r"\\label\{([^}]+)\}", full))
report("all \\ref targets exist", allref <= alllab, str(allref - alllab))
url = "https://github.com/asalqarafi/conformal-joint-extremes-dependence"
report("repository cited in the introduction and in the data statement", url in tex["introduction"] and url in main.split("\\dataavailability")[1])
report("GenAI declaration names Claude and ChatGPT", "Claude (Anthropic)" in main and "ChatGPT (OpenAI)" in main)
report("no 'on request' wording", "on request" not in flat.lower() and "upon request" not in flat.lower())
PUBLIC = [os.path.join(MAN, "main.tex"), os.path.join(MAN, "references.bib")] + glob.glob(os.path.join(MAN, "sections", "*.tex"))
PUBLIC += glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.sh")) + glob.glob(os.path.join(HERE, "figures", "*.py"))
PUBLIC += glob.glob(os.path.join(HERE, "figures", "*.sh")) + [p for p in (os.path.join(ROOT, "README.md"),) if os.path.exists(p)]
HASHES = set(open(os.path.join(HERE, "forbidden.sha256")).read().split())
bad = {}
for p in PUBLIC:
    words = set(re.findall(r"[a-z0-9]+", open(p, encoding="utf-8").read().lower()))
    hit = sorted(w for w in words if hashlib.sha256(w.encode()).hexdigest()[:16] in HASHES)
    if hit:
        bad[os.path.relpath(p, ROOT)] = len(hit)
report("no internal or forbidden terms in manuscript, code or README (hashed list)", not bad, str(bad))
names13 = [p for p in glob.glob(os.path.join(ROOT, "**", "*13*"), recursive=True) if "/.git/" not in p]
report("no file or directory name contains 13", not names13, str(names13))
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
