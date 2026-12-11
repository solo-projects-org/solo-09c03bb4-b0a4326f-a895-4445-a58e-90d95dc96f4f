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

    print()
    if FAILS:
        print(f"SELFTEST FAILED: {len(FAILS)} check(s): {FAILS}")
        sys.exit(1)
    print("SELFTEST ALL PASS")


if __name__ == "__main__":
    main()
