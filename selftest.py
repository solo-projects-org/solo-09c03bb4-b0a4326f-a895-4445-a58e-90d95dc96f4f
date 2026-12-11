#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check for the GSB double-blind matchup API (stdlib only).

Usage:  python3 selftest.py [base_url]
Default base_url: http://127.0.0.1:8000
Exits non-zero if any headline assertion fails.
"""
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL", "http://127.0.0.1:8000")
FAILS = []


def call(method, path, obj=None):
    data = json.dumps(obj).encode() if obj is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def check(name, cond, detail=""):
    print(("PASS" if cond else "FAIL"), name, detail)
    if not cond:
        FAILS.append(name)


def _gate_L(g):
    ev = g.get("evaluation", g)
    return {q["candidate"]: q for q in ev["candidates"]}


def _build_gate_variant(call, k=1.0, flip=False, split=False, with_b2=True):
    """Rebuild the headline gate scenario with optional scaling/flip/split."""
    call("POST", "/api/reset", {})
    s, j = call("POST", "/api/models", {"names": ["c", "d", "e", "f"], "lambda": k})
    assert s == 200, (s, j)

    def ent(l, r, kind, amount):
        if flip:
            l, r = r, l
            kind = "rw" if kind == "lw" else "lw"
        key = "left_wins" if kind == "lw" else "right_wins"
        return {"left": l, "right": r, key: amount, "w": k}

    a = ent("d", "e", "lw", 1000)
    b = ent("e", "d", "lw", 1000)
    if split:
        call("POST", "/api/import", {"round": "r0a", "matches": [b]})
        call("POST", "/api/import", {"round": "r0b", "matches": [a]})
    else:
        call("POST", "/api/import", {"round": "r0", "matches": [a, b]})
    s, g = call("POST", "/api/gates", {"baseline": "c", "candidates": ["d", "e", "f"],
                                       "delta": 32, "tau": 5.84 * k})
    assert s == 200, (s, g)
    gid = g["gate_id"]
    b1 = [ent("d", "c", "rw", 1), ent("c", "e", "rw", 1)]
    if split:
        call("POST", f"/api/gates/{gid}/trials", {"round": "b1b", "matches": [b1[1]]})
        call("POST", f"/api/gates/{gid}/trials", {"round": "b1a", "matches": [b1[0]]})
    else:
        call("POST", f"/api/gates/{gid}/trials", {"round": "b1", "matches": b1})
    if with_b2:
        call("POST", f"/api/gates/{gid}/trials",
             {"round": "b2", "matches": [ent("c", "e", "lw", 1e20)]})
        call("POST", f"/api/gates/{gid}/withdraw", {"round": "b2"})
    s, g = call("GET", f"/api/gates/{gid}")
    assert s == 200, (s, g)
    return gid, g


def gate_selftest(call, check):
    print("\n== sequential double-blind LLR gate (题面基准 c,d,e,f) ==")
    call("POST", "/api/reset", {})
    s, j = call("POST", "/api/models", {"names": ["c", "d", "e", "f"], "lambda": 1})
    check("gate register c,d,e,f lambda=1", s == 200 and j.get("lambda") == 1.0, str(s))
    s, _ = call("POST", "/api/import", {"round": "r0", "matches": [
        {"left": "d", "right": "e", "left_wins": 1000},
        {"left": "e", "right": "d", "left_wins": 1000}]})
    check("gate r0 (d,e)/(e,d) left-win 1e3", s == 200, str(s))
    s, g = call("POST", "/api/gates",
                {"baseline": "c", "candidates": ["d", "e", "f"], "delta": 32, "tau": 5.84})
    check("gate bind c | d,e,f | delta=32 tau=5.84", s == 200 and g.get("gate_id") == "G000001", f"{s}")
    gid = g["gate_id"]
    s, j = call("POST", f"/api/gates/{gid}/trials", {"round": "b1", "matches": [
        {"left": "d", "right": "c", "right_wins": 1},
        {"left": "c", "right": "e", "right_wins": 1}]})
    check("gate b1 baseline trials (gate-local, w=1)", s == 200 and j.get("imported") == 2, f"{s}")
    s, est = call("GET", "/api/estimate")
    check("gate trials stay out of global (2 r0 cells)", s == 200 and est.get("active_cells") == 2,
          f"cells={est.get('active_cells')}")
    s, _ = call("POST", f"/api/gates/{gid}/trials",
                {"round": "b2", "matches": [{"left": "c", "right": "e", "left_wins": 1e20}]})
    s, j = call("POST", f"/api/gates/{gid}/withdraw", {"round": "b2"})
    check("gate b2 (1e20) withdrawn and retired",
          s == 200 and j.get("withdrawn_round") == "b2" and "b2" in j.get("retired_rounds", []), f"{s}")

    s, g = call("GET", f"/api/gates/{gid}")
    m = _gate_L(g)
    print(f"  gamma={g['gamma']:.10f}  L_d={m['d']['L']:.6f} (expect -31.99708)  "
          f"L_e={m['e']['L']:.6f} (expect 5.83716)  L_f={m['f']['L']:.6f}")
    check("L_d ~ -31.99708 (<=1e-5)", abs(m["d"]["L"] + 31.99708) <= 1e-5, f"err={abs(m['d']['L']+31.99708):.2e}")
    check("L_e ~ 5.83716 (<=1e-5)", abs(m["e"]["L"] - 5.83716) <= 1e-5, f"err={abs(m['e']['L']-5.83716):.2e}")
    check("d eliminated / e,f pending / pick e",
          m["d"]["decision"] == "eliminated" and m["e"]["decision"] == "pending"
          and m["f"]["decision"] == "pending" and g["selected"] == "e",
          f"{m['d']['decision']},{m['e']['decision']},{m['f']['decision']} selected={g['selected']}")

    s, t = call("POST", f"/api/gates/{gid}/dispatch", {"seed": 1})
    check("gate dispatch e blind ticket vs c",
          s == 200 and t.get("gate_candidate") == "e" and t.get("pair") == ["c", "e"]
          and bool(t.get("ticket_id")) and {t.get("left_label"), t.get("right_label")} == {"A", "B"},
          f"{s} {t.get('ticket_id')}")
    tid = t["ticket_id"]
    s, rv = call("POST", f"/api/gates/{gid}/orders/{tid}/reveal",
                  {"winner": "e", "round": "r1"})
    check("gate reveal e wins into global r1 + gate", s == 200 and rv.get("record", {}).get("round") == "r1", f"{s}")
    s, g = call("GET", f"/api/gates/{gid}")
    m = _gate_L(g)
    check("e released after reveal (L_e >= tau)",
          m["e"]["decision"] == "passed" and m["e"]["L"] >= 5.84, f"L_e={m['e']['L']:.6f}")
    check("next dispatch picks f", g["selected"] == "f", str(g.get("selected")))
    s, t2 = call("POST", f"/api/gates/{gid}/dispatch", {"seed": 2})
    check("gate dispatch f", s == 200 and t2.get("gate_candidate") == "f" and t2.get("pair") == ["c", "f"], f"{s}")
    s, _ = call("POST", "/api/withdraw", {"round": "r1"})
    s, g = call("GET", f"/api/gates/{gid}")
    m = _gate_L(g)
    check("withdraw r1 purges reveal -> e pending at canonical L",
          m["e"]["decision"] == "pending" and abs(m["e"]["L"] - 5.8371588797) < 1e-9
          and g.get("reveal_count") == 0, f"L_e={m['e']['L']:.10f}")

    # error contract
    s, _ = call("GET", "/api/gates/NOPE")
    check("gate missing -> 404", s == 404, str(s))
    s, j = call("POST", "/api/gates", {"baseline": "ghost", "candidates": ["d"], "delta": 1, "tau": 1})
    check("unregistered baseline -> 404", s == 404 and j.get("error") == "baseline_not_registered", str(s))
    s, j = call("POST", "/api/gates", {"baseline": "c", "candidates": ["d", "d"], "delta": 32, "tau": 5.84})
    check("duplicate candidates -> 400", s == 400 and j.get("error") == "duplicate_candidate", str(s))
    s, j = call("POST", "/api/gates", {"baseline": "c", "candidates": ["d"], "delta": 0, "tau": 5.84})
    check("delta<=0 -> 400", s == 400, str(s))
    call("POST", "/api/reset", {})
    call("POST", "/api/models", {"names": ["c", "d"]})
    call("POST", "/api/gates", {"baseline": "c", "candidates": ["d"], "delta": 32, "tau": 5.84, "gate_id": "only"})
    call("POST", "/api/gates/only/trials", {"round": "b1",
                                             "matches": [{"left": "d", "right": "c", "right_wins": 1}]})
    s, j = call("POST", "/api/gates/only/dispatch", {})
    check("no dispatchable pending -> 409", s == 409 and j.get("error") == "no_dispatchable_candidate", f"{s} {j.get('error')}")

    # invariants: split/reorder, seat flip, withdrawal drift, scale scan
    _, base = _build_gate_variant(call, k=1.0)
    r0 = {c: q["L"] / 5.84 for c, q in _gate_L(base).items()}
    _, sp = _build_gate_variant(call, split=True)
    d_sp = max(abs(_gate_L(sp)[c]["L"] / 5.84 - r0[c]) for c in "def")
    check("split batches + reorder: L/tau diff <= 1e-9", d_sp <= 1e-9, f"maxdiff={d_sp:.2e}")
    _, fl = _build_gate_variant(call, flip=True)
    d_fl = max(abs(_gate_L(fl)[c]["L"] / 5.84 - r0[c]) for c in "def")
    check("seat+outcome flip: L/tau diff <= 1e-9", d_fl <= 1e-9, f"maxdiff={d_fl:.2e}")
    _, nb = _build_gate_variant(call, with_b2=False)
    d_wd = max(abs(_gate_L(nb)[c]["L"] - _gate_L(base)[c]["L"]) for c in "def")
    check("withdraw huge round drift <= 1e-12", d_wd <= 1e-12, f"drift={d_wd:.2e}")
    worst = 0.0
    for k in (1e-180, 1e-120, 1e-60, 1e-1, 1.0, 1e1, 1e60, 1e120, 1e180):
        _, gk = _build_gate_variant(call, k=k)
        rk = {c: q["L"] / (5.84 * k) for c, q in _gate_L(gk).items()}
        worst = max(worst, max(abs(rk[c] - r0[c]) for c in "def"))
    check("w,lambda,tau x 1e-180..1e180: |L/tau-base| <= 1e-9", worst <= 1e-9, f"worst={worst:.2e}")

    # performance shape: 32 models, 400 batches x 400 entries = 160k gate trials
    call("POST", "/api/reset", {})
    names = [f"m{i}" for i in range(32)]
    call("POST", "/api/models", {"names": names, "lambda": 1})
    s, g = call("POST", "/api/gates", {"baseline": "m0", "candidates": names[1:],
                                       "delta": 32, "tau": 5.84, "gate_id": "perf"})
    check("perf gate bind 31 candidates", s == 200, str(s))
    t0 = time.time()
    total = 0
    for b in range(400):
        entries = []
        for j in range(400):
            t = b * 400 + j
            ci = 1 + t % 31
            entries.append([f"m{ci}", "m0"] if t % 2 == 0 else ["m0", f"m{ci}"])
        s, j = call("POST", "/api/gates/perf/trials", {"round": f"pb{b:04d}", "matches": entries})
        if s != 200:
            check("perf batch import", False, f"batch {b} status={s} {str(j)[:120]}")
            break
        total += j.get("imported", 0)
    wall = time.time() - t0
    check("perf: 400 batches x 400 = 160000 entries imported", total == 160000, f"total={total} wall={wall:.1f}s")
    t0 = time.time()
    s, g = call("GET", "/api/gates/perf")
    dt = time.time() - t0
    check("perf: gate evaluation stays fast (<2s) despite 160k entries", s == 200 and dt < 2.0, f"{dt*1000:.0f}ms cells={g.get('evaluation',{}).get('candidates',[{}])[0].get('active_cells')}")


def main():
    s, h = call("GET", "/health")
    check("health", s == 200 and h.get("status") == "healthy", str(s))

    call("POST", "/api/reset", {})
    s, j = call("POST", "/api/models", {"names": ["a", "b", "c"], "lambda": 1})
    check("register a,b,c lambda=1", s == 200 and j.get("lambda") == 1.0, str(j)[:200])

    s, j = call("POST", "/api/import", {"round": "r1", "matches": [
        {"left": "a", "right": "b", "left_wins": 4},
        {"left": "b", "right": "a", "left_wins": 4},
        {"left": "b", "right": "c", "left_wins": 2}]})
    check("import r1", s == 200 and j.get("game_units") == 10.0, str(j)[:200])

    s, j = call("POST", "/api/import",
                {"round": "r2", "matches": [{"left": "a", "right": "b", "left_wins": 1e20}]})
    check("import r2 (1e20)", s == 200, str(j)[:200])

    s, j = call("POST", "/api/withdraw", {"round": "r2"})
    check("withdraw r2 zero-drift", s == 200 and j.get("withdrawn_round") == "r2", str(j)[:200])

    s, e = call("GET", "/api/estimate")
    check("estimate", s == 200 and "theta" in e and "gamma" in e)
    p_ac = e["win_rates"]["a"]["c"]
    std_ac = next(q["std"] for q in e["pairs"] if q["pair"] == ["a", "c"])
    print(f"  P(a>c)={p_ac:.10f} (expect 0.580165 +/-1e-5)")
    print(f"  std(a-c)={std_ac:.10f} (expect 1.180520 +/-1e-5)")
    check("P(a vs c) ~ 0.580165 (<=1e-5)", abs(p_ac - 0.580165) <= 1e-5, f"err={abs(p_ac-0.580165):.2e}")
    check("std(a,c) ~ 1.180520 (<=1e-5)", abs(std_ac - 1.180520) <= 1e-5, f"err={abs(std_ac-1.180520):.2e}")
    check("max-std pair is a,c", e["max_std_pair"]["pair"] == ["a", "c"], str(e["max_std_pair"]["pair"]))

    s, t = call("POST", "/api/blind/orders", {"seed": 1})
    check("dispatch ticket+seed and pair a,c",
          s == 200 and bool(t.get("ticket_id")) and t.get("seed") == 1 and t.get("pair") == ["a", "c"],
          str({k: t.get(k) for k in ("ticket_id", "seed", "pair", "left_model", "right_model")}))
    tid = t["ticket_id"]
    label_of_a = t["left_label"] if t["left_model"] == "a" else t["right_label"]

    s, rv = call("POST", f"/api/blind/orders/{tid}/reveal",
                 {"winner": label_of_a, "round": "r3"})
    check("reveal records w=1 into r3",
          s == 200 and rv.get("record", {}).get("w") == 1.0 and rv["record"]["round"] == "r3", str(rv)[:200])

    s, _ = call("POST", f"/api/blind/orders/{tid}/reveal", {"winner": label_of_a, "round": "r3"})
    check("duplicate reveal rejected 409", s == 409, f"status={s}")

    s, t2 = call("POST", "/api/blind/orders", {"seed": 2})
    s, v = call("POST", f"/api/blind/orders/{t2['ticket_id']}/void", {})
    check("void ticket", s == 200 and v["ticket"]["status"] == "voided", f"status={s}")
    s, _ = call("POST", f"/api/blind/orders/{t2['ticket_id']}/reveal",
                {"winner": "A", "round": "r4"})
    check("reveal after void rejected 409", s == 409, f"status={s}")

    s, _ = call("PUT", "/api/config", {"lambda": 0})
    check("lambda=0 rejected 400", s == 400, f"status={s}")

    # prefix / alias smoke
    s, j = call("GET", "/api/v1/health")
    check("/api/v1 prefix", s == 200 and j.get("status") == "healthy", f"status={s}")
    s, j = call("POST", "/api/v1/blind/seat", {"seed": 7, "pair": ["a", "c"]})
    check("/api/v1 seat alias", s == 200 and j.get("left_model") in ("a", "c"), f"status={s} {str(j)[:120]}")
    s, j = call("POST", "/api/import", {"轮": "rz", "对局": [
        {"左": "a", "右": "c", "左胜": 1}]})
    check("Chinese key import", s == 200 and j.get("imported") == 1, f"status={s} {str(j)[:160]}")

    gate_selftest(call, check)

    print()
    if FAILS:
        print(f"SELFTEST FAILED: {len(FAILS)} check(s): {FAILS}")
        sys.exit(1)
    print("SELFTEST ALL PASS")


if __name__ == "__main__":
    main()
