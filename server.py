#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GSB double-blind matchup API (pure Python standard library).

Implements:
  * model registration + global positive precision lambda (priors N(0,1/lambda))
  * round-based weighted match import / zero-drift round withdrawal
  * MAP fit of theta (model strengths) and gamma (left-seat bias) with the
    inverse Hessian of the negative log-posterior as Gaussian covariance
  * gamma=0 debiased win rates and posterior score-difference std dev
  * blind ticket dispatch: max score-diff std pair (tie -> lexicographically
    smaller name pair), seed-driven balanced seats, anonymized labels
  * reveal (winner + round, w=1) / void with conflict rejection and atomic state

Run:  python3 -I server.py            (PORT env, default 8000)
"""

import gc
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs, unquote

DEFAULT_LAMBDA = 1.0
SEED_SALT_DOMAIN = "gsb-blind-seat-v1"
KEY_BITS = 20
KEY_MASK = (1 << KEY_BITS) - 1
MAX_BODY = 256 * 1024 * 1024


# --------------------------------------------------------------------------- #
# numeric core
# --------------------------------------------------------------------------- #
def sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x) if x < 709.0 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(x) if x > -709.0 else 0.0
    return z / (1.0 + z)


def log_sigmoid(x):
    """Stable natural log of sigmoid(x), safe across the 1e-180..1e180 scan."""
    if x >= 0.0:
        if x >= 709.0:
            return 0.0
        return -math.log1p(math.exp(-x))
    if x <= -745.0:
        return x
    return x - math.log1p(math.exp(x))


# --------------------------------------------------------------------------- #
# sequential double-blind release gate (LLR gate)
# --------------------------------------------------------------------------- #
# The gate binds one registered baseline B to a set of mutually distinct
# candidates.  Each gate-only trial is an oriented weighted Bernoulli cell of a
# candidate X against B.  With the *global* left-seat bias gamma (0 when the
# global model is empty) fixed, the per-trial natural log-likelihood ratio of
# H1 (debiased candidate-vs-baseline gap == delta > 0) against H0 (gap 0)
# is, with s=+1 when the candidate sits on the left and s=-1 on the right,
# z=1 when the candidate won:
#   z=1: w * ( logsig(delta + s*gamma) - logsig(s*gamma) )
#   z=0: w * ( logsig(-delta - s*gamma) - logsig(-s*gamma) )
# Summing the active (non-withdrawn) gate cells gives L.  L >= tau -> pass,
# L <= -tau -> eliminate, otherwise pending.  Dispatch picks the pending
# candidate with largest |L| (lexicographically smallest name on ties) and
# creates the existing deterministic-seed balanced left/right blind ticket
# against the baseline; its reveal is recorded both globally and in the gate.
GATE_DECISION_PASS = "passed"
GATE_DECISION_ELIM = "eliminated"
GATE_DECISION_PENDING = "pending"
GATE_DECISION_ZH = {GATE_DECISION_PASS: "放行",
                   GATE_DECISION_ELIM: "淘汰",
                   GATE_DECISION_PENDING: "待定"}

GATE_ID_KEYS = ("gate_id", "gate", "gid", "gate_ref", "gate_name", "id", "name",
                "门禁id", "门禁编号", "门禁")
BASELINE_KEYS = ("baseline", "baseline_model", "baseline_name", "base", "base_model",
                 "anchor", "reference", "ref_model", "ref", "center", "benchmark",
                 "基线", "基准", "在册基线", "基准模型", "对照基线")
CANDIDATE_KEYS = ("candidates", "candidate_list", "candidate_models", "challengers",
                  "challenger_list", "challenger", "models", "model_names", "names",
                  "contestants", "entries_names", "候选", "候选模型", "候选名单",
                  "挑战者", "挑战者名单", "名单")
DELTA_KEYS = ("delta", "δ", "Delta", "DELTA", "margin", "gap", "score_gap",
              "debiased_gap", "debiased_delta", "target_delta", "effect_size",
              "positive_gap", "分差", "去偏分差", "正去偏分差", "超基线分差")
TAU_KEYS = ("tau", "τ", "Tau", "TAU", "threshold", "thresh", "threshold_llr",
            "llr_threshold", "cutoff", "bound", "limit", "decision_threshold",
            "阈值", "门限", "放行阈值", "判定阈值")
GATE_TRIAL_EXTRA_KEYS = ("trials", "trial", "trial_matches", "observations", "obs",
                         "tests", "test_cases", "probes", "gate_matches", "gate_trials",
                         "试测", "试测记录", "试验", "试测对局")
GATE_BATCH_EXTRA_KEYS = ("gate_batches", "trial_batches", "gate_rounds")
GATE_CANDIDATE_FIELD_KEYS = ("candidate", "candidate_model", "candidate_name",
                             "challenger", "challenger_model", "候选", "候选模型",
                             "候选名", "挑战者")
GATE_BASELINE_FIELD_KEYS = ("baseline", "baseline_model", "base", "anchor",
                            "基线", "基准", "对照")
SEAT_SIGN_KEYS = ("seat", "side", "position", "seat_side", "candidate_seat",
                  "席位", "座位", "左右席")


def gate_cell_loglr(sign, won, weight, delta, gamma):
    """Weighted per-cell log LR of gap=delta vs gap=0 at fixed global gamma."""
    if won == 1:
        return weight * (log_sigmoid(delta + sign * gamma)
                         - log_sigmoid(sign * gamma))
    return weight * (log_sigmoid(-delta - sign * gamma)
                     - log_sigmoid(-sign * gamma))


def gate_evaluate(gate, gamma):
    """Evaluate every bound candidate from active gate cells at global gamma."""
    delta = gate["delta"]
    tau = gate["tau"]
    merged = {}
    for rd in gate["rounds"].values():
        for key, w in rd["cells"].items():
            merged[key] = merged.get(key, 0.0) + w
    for key, w in gate["reveal_cells"].items():
        merged[key] = merged.get(key, 0.0) + w
    by_cand = {c: [] for c in gate["candidates"]}
    for (cand, sign, won), w in merged.items():
        if cand in by_cand:
            by_cand[cand].append((sign, won, w))
    candidates = []
    for cand in gate["candidates"]:
        terms = []
        total_units = 0.0
        cell_views = []
        for sign, won, w in sorted(by_cand[cand], key=lambda t: (t[0], t[1])):
            contrib = gate_cell_loglr(sign, won, w, delta, gamma)
            terms.append(contrib)
            total_units += w
            cell_views.append({"seat_sign": sign, "candidate_won": won,
                               "weight": w, "contribution": contrib})
        L = math.fsum(terms) if terms else 0.0
        if L == 0.0:
            L = 0.0
        abs_l = abs(L)
        if L >= tau:
            decision = GATE_DECISION_PASS
        elif L <= -tau:
            decision = GATE_DECISION_ELIM
        else:
            decision = GATE_DECISION_PENDING
        zh = GATE_DECISION_ZH[decision]
        candidates.append({
            "candidate": cand, "name": cand, "model": cand, "candidate_name": cand,
            "L": L, "llr": L, "LR": L, "log_lr": L, "log_likelihood_ratio": L,
            "log_likelihood_ratio_delta_vs_0": L, "L_delta_vs_0": L,
            "log_lr_delta_vs_zero": L, "score": L, "value": L, "statistic": L,
            "abs_L": abs_l, "abs_llr": abs_l, "abs_log_lr": abs_l,
            "delta": delta, "tau": tau, "threshold": tau,
            "pass_threshold": tau, "eliminate_threshold": -tau,
            "decision": decision, "status": decision, "verdict": decision,
            "state": decision, "outcome": decision, "result": zh,
            "decision_zh": zh, "verdict_zh": zh, "state_zh": zh,
            "label_zh": zh, "release_label": zh,
            "is_passed": decision == GATE_DECISION_PASS,
            "is_eliminated": decision == GATE_DECISION_ELIM,
            "is_pending": decision == GATE_DECISION_PENDING,
            "passed": decision == GATE_DECISION_PASS,
            "eliminated": decision == GATE_DECISION_ELIM,
            "pending": decision == GATE_DECISION_PENDING,
            "pass": decision == GATE_DECISION_PASS,
            "release": decision == GATE_DECISION_PASS,
            "released": decision == GATE_DECISION_PASS,
            "reject": decision == GATE_DECISION_ELIM,
            "rejected": decision == GATE_DECISION_ELIM,
            "undecided": decision == GATE_DECISION_PENDING,
            "can_release": decision == GATE_DECISION_PASS,
            "dispatchable": decision == GATE_DECISION_PENDING,
            "decision_short": {GATE_DECISION_PASS: "pass",
                               GATE_DECISION_ELIM: "eliminate",
                               GATE_DECISION_PENDING: "pending"}[decision],
            "release_token": {GATE_DECISION_PASS: "release",
                              GATE_DECISION_ELIM: "reject",
                              GATE_DECISION_PENDING: "pending"}[decision],
            "trial_units": total_units, "weight_units": total_units,
            "active_cells": len(cell_views), "cells": cell_views,
        })
    pending = [q for q in candidates if q["decision"] == GATE_DECISION_PENDING]
    # Largest |L| first; exact tie -> lexicographically smaller candidate name.
    pending.sort(key=lambda q: (-q["abs_L"], q["candidate"]))
    return {
        "gamma": gamma, "global_gamma": gamma,
        "delta": delta, "tau": tau,
        "candidates": candidates,
        "pending": [q["candidate"] for q in pending],
        "dispatchable": [q["candidate"] for q in pending],
        "selected": pending[0]["candidate"] if pending else None,
        "decisions": {q["candidate"]: q["decision"] for q in candidates},
        "L_map": {q["candidate"]: q["L"] for q in candidates},
    }


def gate_seat_sign_from_value(v):
    if v is None:
        return 1
    if isinstance(v, bool):
        return 1 if v else -1
    if isinstance(v, (int, float)):
        return 1 if int(v) in (0, 1) and int(v) == 0 else (-1 if int(v) == 1 else 1)
    s = str(v).strip().lower()
    if s in ("right", "r", "away", "rightside", "right_side", "1", "b", "blue",
             "you", "右", "右方", "右侧", "右席", "客"):
        return -1
    return 1


def iter_gate_cells(entry, gate):
    """Yield (candidate_name, seat_sign, candidate_won, weight) for an entry.

    Accepts every original match-entry dialect plus explicit
    {"candidate": X, "baseline": B, "winner": ..., "seat": "left|right"}
    shorthand.  Raises ApiError(400) for anything not a candidate-vs-baseline
    trial of a bound candidate.
    """
    e = entry
    base = gate["baseline"]
    bound = set(gate["candidates"])
    if isinstance(e, dict) and not (pick_key(e, LEFT_KEYS, None)
                                     or pick_key(e, RIGHT_KEYS, None)
                                     or pick_key(e, PAIR_KEYS, None)):
        cv = pick_key(e, GATE_CANDIDATE_FIELD_KEYS, None)
        if cv is not None:
            cand = normalize_name(cv)
            bv = pick_key(e, GATE_BASELINE_FIELD_KEYS, None)
            base_n = normalize_name(bv) if bv is not None else base
            if not cand:
                raise ApiError(400, "invalid_candidate", "gate trial candidate name is empty")
            if base_n != base:
                raise ApiError(400, "baseline_mismatch",
                               f"gate {gate['id']} baseline is {base!r}, got {base_n!r}")
            if cand != base and cand not in bound:
                raise ApiError(400, "candidate_not_bound",
                               f"candidate {cand!r} is not bound to gate {gate['id']}")
            sign = gate_seat_sign_from_value(pick_key(e, SEAT_SIGN_KEYS, None))
            syn = dict(e)
            if sign == 1:
                syn["left"] = cand
                syn["right"] = base_n
            else:
                syn["left"] = base_n
                syn["right"] = cand
            e = syn
    parsed = parse_match_entry(e)
    if isinstance(parsed, tuple) and len(parsed) == 2 and parsed[0] == "__multi__":
        expanded = parsed[1]
    else:
        expanded = [parsed]
    for lname, rname, y, w in expanded:
        if lname == base and rname in bound:
            yield rname, -1, (1 - y), w
        elif rname == base and lname in bound:
            yield lname, 1, y, w
        elif lname == base and rname == base:
            raise ApiError(400, "invalid_gate_trial", "trial cannot pair the baseline with itself")
        else:
            raise ApiError(400, "gate_pair_mismatch",
                          f"gate trials must pair baseline {base!r} with one of "
                          f"{gate['candidates']}; got [{lname!r}, {rname!r}]")


class SingularMatrix(Exception):
    pass


def solve_linear(a, b):
    """Solve A x = b by Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        best = abs(m[col][col])
        for r in range(col + 1, n):
            v = abs(m[r][col])
            if v > best:
                best = v
                piv = r
        if best == 0.0 or not math.isfinite(best):
            raise SingularMatrix("zero pivot")
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        row = m[col]
        for j in range(col, n + 1):
            row[j] /= pv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f:
                mr = m[r]
                for j in range(col, n + 1):
                    mr[j] -= f * row[j]
    return [m[i][n] for i in range(n)]


def invert_matrix(h):
    """Invert H via one Gauss-Jordan pass on [H | I] with partial pivoting."""
    n = len(h)
    m = [h[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    w = 2 * n
    for col in range(n):
        piv = col
        best = abs(m[col][col])
        for r in range(col + 1, n):
            v = abs(m[r][col])
            if v > best:
                best = v
                piv = r
        if best == 0.0 or not math.isfinite(best):
            raise SingularMatrix("zero pivot")
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        row = m[col]
        for j in range(col, w):
            row[j] /= pv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f:
                mr = m[r]
                for j in range(col, w):
                    mr[j] -= f * row[j]
    return [row[n:] for row in m]


def neg_log_posterior(p, obs, lam):
    d = len(p)
    v = 0.5 * lam * sum(x * x for x in p)
    for li, ri, y, w in obs:
        eta = p[li] - p[ri] + p[d - 1]
        pr = sigmoid(eta)
        if y == 1:
            v -= w * math.log(pr if pr > 1e-300 else 1e-300)
        else:
            v -= w * math.log((1.0 - pr) if (1.0 - pr) > 1e-300 else 1e-300)
    return v


def grad_hessian(p, obs, lam):
    d = len(p)
    g = [lam * x for x in p]
    h = [[0.0] * d for _ in range(d)]
    for k in range(d):
        h[k][k] += lam
    gi = d - 1  # gamma coordinate
    for li, ri, y, w in obs:
        eta = p[li] - p[ri] + p[gi]
        pr = sigmoid(eta)
        e = pr - y
        g[li] += w * e
        g[ri] -= w * e
        g[gi] += w * e
        q = w * pr * (1.0 - pr)
        h[li][li] += q
        h[ri][ri] += q
        h[gi][gi] += q
        h[li][ri] -= q
        h[ri][li] -= q
        h[li][gi] += q
        h[gi][li] += q
        h[ri][gi] -= q
        h[gi][ri] -= q
    return g, h


def fit_map(obs, lam, d):
    """MAP via damped Newton (Armijo). Strictly convex: lam > 0."""
    p = [0.0] * d
    last_move = 1.0
    for _it in range(80):
        g, h = grad_hessian(p, obs, lam)
        try:
            delta = solve_linear(h, [-v for v in g])
            if not all(math.isfinite(v) for v in delta):
                raise SingularMatrix("non-finite step")
        except SingularMatrix:
            h2 = [row[:] for row in h]
            jit = 1e-11 * max(1.0, max(abs(h[i][i]) for i in range(d)))
            for i in range(d):
                h2[i][i] += jit
            delta = solve_linear(h2, [-v for v in g])
        gd = sum(g[i] * delta[i] for i in range(d))
        L = neg_log_posterior(p, obs, lam)
        step = 1.0
        moved = False
        for _ls in range(70):
            pn = [p[i] + step * delta[i] for i in range(d)]
            if all(math.isfinite(v) for v in pn):
                ln = neg_log_posterior(pn, obs, lam)
                scale = max(1.0, abs(L))
                if math.isfinite(ln) and ln <= L + 1e-4 * step * gd + 1e-24 * scale:
                    p = pn
                    last_move = step * max(abs(delta[i]) for i in range(d))
                    moved = True
                    break
            step *= 0.5
        if not moved:
            # conservative gradient-ish safeguard
            for i in range(d):
                p[i] -= 1e-4 * g[i] / max(1.0, abs(h[i][i]))
            last_move = 1e-4
        if last_move < 1e-14:
            break
    # final Newton polish (quadratic convergence near the optimum)
    for _ in range(6):
        g, h = grad_hessian(p, obs, lam)
        try:
            delta = solve_linear(h, [-v for v in g])
        except SingularMatrix:
            break
        if not all(math.isfinite(v) for v in delta):
            break
        move = max(abs(v) for v in delta)
        for i in range(d):
            p[i] += delta[i]
        if move < 1e-15:
            break
    return p


def hessian_at(p, obs, lam, d):
    _, h = grad_hessian(p, obs, lam)
    return h


# --------------------------------------------------------------------------- #
# request parsing helpers
# --------------------------------------------------------------------------- #
def as_float(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if s == "":
            raise ValueError("empty number")
        return float(s)
    raise ValueError("not a number")


def pick_key(obj, keys, default=None):
    if not isinstance(obj, dict):
        return default
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    low = {str(k).lower(): v for k, v in obj.items()}
    for k in keys:
        kl = k.lower()
        if kl in low and low[kl] is not None:
            return low[kl]
    return default


LEFT_KEYS = ("left", "left_model", "left_name", "left_player", "left_id",
             "left_side", "left_team", "hometeam", "home", "l", "red",
             "leftmodel", "leftname", "zuo", "left_side_name", "左", "左方", "左侧", "左模型")
RIGHT_KEYS = ("right", "right_model", "right_name", "right_player", "right_id",
              "right_side", "right_team", "awayteam", "away", "r", "blue",
              "rightmodel", "rightname", "you", "right_side_name", "右", "右方", "右侧", "右模型")
LW_KEYS = ("left_wins", "left_win", "leftwon", "lw", "wins_left", "left_victories",
           "left_count", "left_score_wins", "left_winning", "left胜", "左胜", "左方胜")
RW_KEYS = ("right_wins", "right_win", "rightwon", "rw", "wins_right", "right_victories",
           "right_count", "right_score_wins", "right_winning", "right胜", "右胜", "右方胜")
WINNER_KEYS = ("winner", "winning_side", "win_side", "winner_side", "outcome", "result",
               "victor", "winner_label", "win", "who_won", "winner_name", "胜方", "胜者", "结果")
COUNT_KEYS = ("count", "n", "num", "number", "games", "matches", "times", "repeat",
             "repeats", "copies", "qty", "quantity", "k", "multiplicity", "次数", "局数")
WEIGHT_KEYS = ("w", "weight", "weights", "match_weight", "field_weight", "importance", "权重", "场权")
PAIR_KEYS = ("pair", "models", "players", "contestants", "match", "matchup", "duel", "vs")
ENTRIES_KEYS = ("matches", "games", "records", "items", "data", "entries", "match_list",
                "battles", "duels", "list", "对局", "比赛", "对局列表", "记录", "数据", "场次", "赛果")
BATCH_KEYS = ("rounds", "batches", "imports", "batch_list", "批次", "轮次")
ROUND_KEYS = ("round", "round_id", "round_no", "round_number", "round_index",
              "r", "轮", "轮号", "回合", "轮次")
GATE_TRIAL_KEYS = GATE_TRIAL_EXTRA_KEYS + ENTRIES_KEYS
GATE_BATCH_KEYS = GATE_BATCH_EXTRA_KEYS + BATCH_KEYS


class ApiError(Exception):
    def __init__(self, status, code, message, extra=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.extra = extra or {}


def normalize_name(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    s = str(v).strip()
    return s if s else None


def resolve_side_winner(winner, lname, rname):
    """Return y=1 if left won, y=0 if right won; raise ApiError otherwise."""
    if winner is None:
        raise ApiError(400, "invalid_match", "missing winner/outcome")
    if isinstance(winner, dict):
        winner = pick_key(winner, ("label", "model", "name", "id", "side", "winner"), None)
    if isinstance(winner, bool):
        return 1 if winner else 0
    if isinstance(winner, (int, float)):
        if int(winner) == 0:
            return 1  # index 0 of [left, right]
        if int(winner) == 1:
            return 0
        raise ApiError(400, "invalid_winner", f"bad winner index: {winner}")
    w = str(winner).strip()
    wl = w.lower()
    if w in (lname,) or wl == str(lname).lower():
        return 1
    if w in (rname,) or wl == str(rname).lower():
        return 0
    if wl in ("left", "l", "home", "leftside", "left_side", "0", "a", "red", "zuo", "左", "左方", "左侧", "左席"):
        return 1
    if wl in ("right", "r", "away", "rightside", "right_side", "1", "b", "blue", "you", "右", "右方", "右侧", "右席"):
        return 0
    # anonymized labels A/B are resolved by the ticket layer, not here
    raise ApiError(400, "invalid_winner", f"cannot resolve winner {winner!r}")


def extract_pair_names(e):
    """Return (left_name, right_name) from an entry, or raise."""
    l = normalize_name(pick_key(e, LEFT_KEYS))
    r = normalize_name(pick_key(e, RIGHT_KEYS))
    if l and r:
        return l, r
    pv = pick_key(e, PAIR_KEYS)
    if isinstance(pv, dict):
        pl = normalize_name(pick_key(pv, LEFT_KEYS + ("a", "first", "one")))
        pr = normalize_name(pick_key(pv, RIGHT_KEYS + ("b", "second", "two")))
        if pl and pr:
            return pl, pr
    if isinstance(pv, (list, tuple)) and len(pv) >= 2:
        a, b = normalize_name(pv[0]), normalize_name(pv[1])
        if a and b:
            return a, b
    if isinstance(pv, str):
        s = pv.strip()
        for sep in (" vs ", " VS ", " v ", " V ", "：", ":", "|", " - ", "–", "—"):
            if sep in s:
                a, b = s.split(sep, 1)
                a, b = normalize_name(a), normalize_name(b)
                if a and b:
                    return a, b
        if len(s) == 2 and re.fullmatch(r"[A-Za-z0-9_]", s):
            pass
    raise ApiError(400, "invalid_match", "entry needs left/right model names")


def parse_match_entry(e):
    """Parse one match entry into (lname, rname, y, weight).

    Aggregated win counts (e.g. left_wins=4) become weighted Bernoulli cells;
    repeated single results (winner + count) likewise.
    """
    if isinstance(e, (list, tuple)):
        if len(e) == 2:
            l, r = normalize_name(e[0]), normalize_name(e[1])
            return l, r, 1, 1.0
        l, r = normalize_name(e[0]), normalize_name(e[1])
        third = e[2]
        if isinstance(third, bool):
            y = 1 if third else 0
            w = as_float(e[3]) if len(e) > 3 else 1.0
            return l, r, y, max(w, 0.0)
        if isinstance(third, (int, float)):
            # Prose shorthand [left, right, left-win-count/weight] -> left wins.
            w = float(third)
            y = 1
            if len(e) > 3 and e[3] is not None:
                y = resolve_side_winner(e[3], l, r)
            return l, r, y, max(w, 0.0)
        y = resolve_side_winner(third, l, r)
        w = as_float(e[3]) if len(e) > 3 else 1.0
        return l, r, y, max(w, 0.0)
    if not isinstance(e, dict):
        raise ApiError(400, "invalid_match", f"bad entry: {e!r}")
    lname, rname = extract_pair_names(e)
    wv = pick_key(e, WEIGHT_KEYS, 1.0)
    try:
        w = as_float(wv)
    except (ValueError, TypeError):
        raise ApiError(400, "invalid_weight", f"bad weight {wv!r}")
    if not math.isfinite(w) or w <= 0.0:
        raise ApiError(400, "invalid_weight", "weight must be a positive finite number")
    lw = pick_key(e, LW_KEYS, None)
    rw = pick_key(e, RW_KEYS, None)
    cnt = pick_key(e, COUNT_KEYS, 1)
    try:
        mult = as_float(cnt)
    except (ValueError, TypeError):
        raise ApiError(400, "invalid_count", f"bad count {cnt!r}")
    if not math.isfinite(mult) or mult < 0.0:
        raise ApiError(400, "invalid_count", "count must be non-negative finite")
    out = []
    if lw is not None or rw is not None:
        try:
            lwn = as_float(lw) if lw is not None else 0.0
            rwn = as_float(rw) if rw is not None else 0.0
        except (ValueError, TypeError):
            raise ApiError(400, "invalid_win_count", "win counts must be numbers")
        if lwn < 0 or rwn < 0 or not (math.isfinite(lwn) and math.isfinite(rwn)):
            raise ApiError(400, "invalid_win_count", "win counts must be non-negative finite")
        if lwn > 0:
            out.append((lname, rname, 1, w * lwn))
        if rwn > 0:
            out.append((lname, rname, 0, w * rwn))
        if not out:
            raise ApiError(400, "invalid_match", "entry has zero wins")
    else:
        winner = pick_key(e, WINNER_KEYS, None)
        if winner is None:
            # default: an entry with no outcome is a left-win unit? No -- reject.
            raise ApiError(400, "invalid_match", "entry needs winner/outcome or win counts")
        y = resolve_side_winner(winner, lname, rname)
        if mult > 0:
            out.append((lname, rname, y, w * mult))
    return out[0] if len(out) == 1 else ("__multi__", out)


# --------------------------------------------------------------------------- #
# store / domain
# --------------------------------------------------------------------------- #
def cell_key(li, ri, y):
    return ((li << KEY_BITS) | ri) << 1 | (1 if y else 0)


def decode_key(k):
    y = k & 1
    t = k >> 1
    ri = t & KEY_MASK
    li = t >> KEY_BITS
    return li, ri, y


def seed_to_int(seed):
    if seed is None:
        return secrets.randbits(64)
    if isinstance(seed, bool):
        return int(seed)
    if isinstance(seed, int):
        return seed & ((1 << 64) - 1)
    if isinstance(seed, float):
        return int(seed) & ((1 << 64) - 1)
    s = str(seed)
    try:
        f = float(s)
        if re.fullmatch(r"\s*[-+]?\d+(\.0+)?\s*", s):
            return int(float(s)) & ((1 << 64) - 1)
        return int(f) & ((1 << 64) - 1)
    except ValueError:
        pass
    digest = hashlib.sha256((SEED_SALT_DOMAIN + "|" + s).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def seat_bits(seed_int, u, v, salt):
    """Deterministic, well-mixed seat/label bits for canonical pair u<v."""
    msg = f"{SEED_SALT_DOMAIN}|{seed_int}|{u}|{v}|{salt}".encode("utf-8")
    d = hashlib.sha256(msg).digest()
    return d[0] & 1, d[1] & 1, d[2] & 1


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset()
        self.salt = secrets.token_hex(16)
        self.booted = time.time()

    def reset(self):
        with self.lock:
            self.models = OrderedDict()   # name -> mid
            self.lam = DEFAULT_LAMBDA
            self.rounds = OrderedDict()    # rid(str) -> {"cells": {key: W}}
            self.global_cells = {}        # key -> W (incremental, rebuilt on withdrawal)
            self.tickets = OrderedDict()  # tid -> ticket dict
            self.ticket_seq = 0
            self.game_units = 0.0
            self.gates = OrderedDict()    # gid(str) -> gate dict (sequential LLR gates)
            self.gate_seq = 0
            gc.collect()

    # -- models ------------------------------------------------------------- #
    def register(self, names, lam=None):
        with self.lock:
            created, existed = [], []
            for nm in names:
                nm = normalize_name(nm)
                if not nm:
                    raise ApiError(400, "invalid_model_name", "model name must be non-empty")
                if nm in self.models:
                    existed.append(nm)
                else:
                    self.models[nm] = len(self.models)
                    created.append(nm)
            if lam is not None:
                self.set_lambda(lam, _locked=True)
            return list(self.models.keys()), created, existed, self.lam

    def set_lambda(self, lam, _locked=False):
        if not _locked:
            self.lock.acquire()
        try:
            try:
                lv = as_float(lam)
            except (ValueError, TypeError):
                raise ApiError(400, "invalid_lambda", f"lambda must be a positive number, got {lam!r}")
            if not math.isfinite(lv) or lv <= 0.0:
                raise ApiError(400, "invalid_lambda", "lambda must be a positive finite number")
            self.lam = lv
            return lv
        finally:
            if not _locked:
                self.lock.release()

    def mid(self, name):
        if name not in self.models:
            self.models[name] = len(self.models)
        return self.models[name]

    # -- rounds / import ----------------------------------------------------- #
    def _apply_entry_list(self, rid, parsed_list):
        """parsed_list: list of parse_match_entry results (each a tuple or
        ('__multi__', list)). Builds pending cells, validates names, commits."""
        rc = self.rounds.get(rid)
        if rc is None:
            rc = {"cells": {}}
            self.rounds[rid] = rc
        pending = {}
        units = 0.0
        auto = []
        expanded = []
        for parsed in parsed_list:
            if isinstance(parsed, tuple) and len(parsed) == 2 and parsed[0] == "__multi__":
                expanded.extend(parsed[1])
            else:
                expanded.append(parsed)
        for lname, rname, y, w in expanded:
            li = self.mid(lname)
            ri = self.mid(rname)
            if lname not in auto and lname not in getattr(self, "_known_before", set()):
                pass
            k = cell_key(li, ri, y)
            pending[k] = pending.get(k, 0.0) + w
            units += w
        # commit
        for k, w in pending.items():
            rc["cells"][k] = rc["cells"].get(k, 0.0) + w
            self.global_cells[k] = self.global_cells.get(k, 0.0) + w
        self.game_units += units
        return len(expanded), units, len(pending)

    def import_round(self, rid_raw, entries):
        rid = "" if rid_raw is None else str(rid_raw)
        if not rid:
            raise ApiError(400, "round_required", "round id is required")
        if not isinstance(entries, list) or not entries:
            raise ApiError(400, "empty_import", "matches must be a non-empty list")
        with self.lock:
            # parse everything before mutating (atomic on malformed payload)
            parsed = [parse_match_entry(e) for e in entries]
            count, units, cells = self._apply_entry_list(rid, parsed)
            return {
                "ok": True, "round": rid, "imported": count,
                "game_units": units, "cells": cells,
                "models": list(self.models.keys()), "lambda": self.lam,
            }

    def import_many(self, batches):
        """Atomic multi-round import: validate/parse all, then commit."""
        with self.lock:
            plan = []
            for b in batches:
                if not isinstance(b, dict):
                    raise ApiError(400, "invalid_batch", "each batch must be an object")
                rid_raw = pick_key(b, ROUND_KEYS, None)
                rid = str(rid_raw) if rid_raw is not None else ""
                if not rid:
                    raise ApiError(400, "round_required", "each batch needs a round id")
                ents = pick_key(b, ENTRIES_KEYS, None)
                if not isinstance(ents, list):
                    raise ApiError(400, "empty_import", f"round {rid} needs a matches list")
                plan.append((rid, [parse_match_entry(e) for e in ents]))
            results = []
            for rid, parsed in plan:
                count, units, cells = self._apply_entry_list(rid, parsed)
                results.append({"round": rid, "imported": count, "game_units": units, "cells": cells})
            return {"ok": True, "rounds": results, "models": list(self.models.keys()), "lambda": self.lam}

    def withdraw_round(self, rid_raw):
        rid = str(rid_raw)
        with self.lock:
            if rid not in self.rounds:
                raise ApiError(404, "round_not_found", f"round {rid!r} does not exist")
            rd = self.rounds.pop(rid)
            removed_cells = len(rd["cells"])
            removed_units = sum(rd["cells"].values())
            # Rebuild global aggregates from remaining rounds. This is the
            # zero-drift guarantee: huge weights absorbed by float addition
            # cannot be subtracted away; recomputation restores exact state.
            g = {}
            for rdata in self.rounds.values():
                for k, w in rdata["cells"].items():
                    g[k] = g.get(k, 0.0) + w
            self.global_cells = g
            self.game_units = sum(w for rd2 in self.rounds.values() for w in rd2["cells"].values())
            # Gate blind reveals were recorded into this global round; their
            # gate-side trial cells must disappear with the round (rebuild,
            # never subtract), returning linked gates to their prior state.
            self._purge_gate_reveal_round(rid)
            return {"ok": True, "withdrawn_round": rid, "removed_cells": removed_cells,
                    "removed_game_units": removed_units, "remaining_rounds": len(self.rounds)}

    def _purge_gate_reveal_round(self, rid):
        """Remove gate reveal trials tagged with a withdrawn global round."""
        for gate in self.gates.values():
            kept = [rec for rec in gate["reveals"] if rec.get("round") != rid]
            if len(kept) == len(gate["reveals"]):
                continue
            gate["reveals"] = kept
            cells = {}
            for rec in kept:
                key = (rec["candidate"], rec["sign"], rec["won"])
                cells[key] = cells.get(key, 0.0) + rec["w"]
            gate["reveal_cells"] = cells

    # -- estimation ---------------------------------------------------------- #
    def estimate(self):
        with self.lock:
            names = list(self.models.keys())
            n = len(names)
            d = n + 1
            lam = self.lam
            obs = []
            for k, w in self.global_cells.items():
                li, ri, y = decode_key(k)
                obs.append((li, ri, y, w))
            p = fit_map(obs, lam, d) if n > 0 else [0.0] * d
            gamma = p[n] if n > 0 else 0.0
            h = hessian_at(p, obs, lam, d) if n > 0 else [[lam if i == j else 0.0 for j in range(d)] for i in range(d)]
            try:
                cov = invert_matrix(h)
                cov_ok = True
            except SingularMatrix:
                h2 = [row[:] for row in h]
                jit = 1e-10 * max(1.0, max(abs(h[i][i]) for i in range(d)))
                for i in range(d):
                    h2[i][i] += jit
                cov = invert_matrix(h2)
                cov_ok = False
            theta = p[:n]
            win = {nm: {} for nm in names}
            for i in range(n):
                for j in range(n):
                    win[names[i]][names[j]] = sigmoid(theta[i] - theta[j])
            pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    u, v = names[i], names[j]
                    if u > v:
                        u, v = v, u
                    iu, iv = self.models[u], self.models[v]
                    pr = sigmoid(theta[iu] - theta[iv])  # gamma=0 debiased
                    var = cov[iu][iu] + cov[iv][iv] - 2.0 * cov[iu][iv]
                    std = math.sqrt(max(var, 0.0))
                    pairs.append({
                        "pair": [u, v],
                        "models": [u, v],
                        "left": u,
                        "right": v,
                        "theta_diff": theta[iu] - theta[iv],
                        "win_rate": pr,
                        "debiased_win_rate": pr,
                        "p": pr,
                        "probability": pr,
                        "win_prob": pr,
                        "win_rate_left": pr,
                        "std": std,
                        "score_std": std,
                        "score_diff_std": std,
                        "diff_std": std,
                        "score_diff_std_dev": std,
                        "variance": var,
                        "covariance_entry": cov[iu][iv],
                    })
            pairs.sort(key=lambda q: (-q["std"], q["pair"][0], q["pair"][1]))
            std_map = {f"{q['pair'][0]}|{q['pair'][1]}": q["std"] for q in pairs}
            flat_win = {}
            for i in range(n):
                for j in range(n):
                    flat_win[f"{names[i]}_vs_{names[j]}"] = win[names[i]][names[j]]
                    flat_win[f"{names[i]}-{names[j]}"] = win[names[i]][names[j]]
            return {
                "ok": True,
                "lambda": lam,
                "precision": lam,
                "prior_variance": 1.0 / lam,
                "models": names,
                "model_count": n,
                "parameter_names": names + ["gamma"],
                "theta": dict(zip(names, theta)),
                "thetas": dict(zip(names, theta)),
                "theta_vector": theta,
                "gamma": gamma,
                "bias": gamma,
                "gamma_hat": gamma,
                "map": {"theta": dict(zip(names, theta)), "gamma": gamma},
                "hessian": h,
                "covariance": cov,
                "covariance_ok": cov_ok,
                "marginal_std": {nm: math.sqrt(max(cov[self.models[nm]][self.models[nm]], 0.0)) for nm in names},
                "pairs": pairs,
                "ranked_pairs": [q["pair"] for q in pairs],
                "win_rates": win,
                "debiased_win_rates": win,
                "win_rate_map": flat_win,
                "stds": std_map,
                "max_std_pair": pairs[0] if pairs else None,
                "total_game_units": self.game_units,
                "active_cells": len(self.global_cells),
                "rounds": {rid: {"cells": len(rd["cells"]),
                                 "game_units": sum(rd["cells"].values())}
                           for rid, rd in self.rounds.items()},
                "round_count": len(self.rounds),
                "ticket_count": len(self.tickets),
            }

    # -- blind tickets ------------------------------------------------------- #
    def choose_pair(self, forced=None):
        est = self.estimate()
        if est["model_count"] < 2:
            raise ApiError(409, "not_enough_models", "at least two registered models are required")
        if forced:
            if isinstance(forced, str):
                parts = re.split(r"[,|\s]+", forced.strip())
                forced = [p for p in parts if p]
            if isinstance(forced, dict):
                forced = [pick_key(forced, LEFT_KEYS, None), pick_key(forced, RIGHT_KEYS, None)]
            if not isinstance(forced, (list, tuple)) or len(forced) < 2:
                raise ApiError(400, "bad_pair", "pair must be [left, right] or 'a,c'")
            u, v = normalize_name(forced[0]), normalize_name(forced[1])
            if not u or not v or u == v:
                raise ApiError(400, "bad_pair", "pair must contain two distinct model names")
            with self.lock:
                self.mid(u)
                self.mid(v)
            for q in est["pairs"]:
                if q["pair"] == sorted([u, v]):
                    return q, est
            raise ApiError(400, "pair_not_found", f"pair {[u, v]} unavailable")
        return est["pairs"][0], est

    def dispatch(self, seed=None, forced_pair=None):
        with self.lock:
            q, est = self.choose_pair(forced_pair)
            return self._make_ticket(q["pair"][0], q["pair"][1], seed, q["std"])

    def _make_ticket(self, u, v, seed=None, std=None):
        """Create and store a deterministic-seed balanced blind ticket for the
        canonical sorted pair [u, v]."""
        si = seed_to_int(seed)
        bit, lbit, _ = seat_bits(si, u, v, self.salt)
        left_model, right_model = (u, v) if bit == 0 else (v, u)
        labels = ("A", "B") if lbit == 0 else ("B", "A")
        left_label, right_label = labels[0], labels[1]
        mapping = {left_label: left_model, right_label: right_model}
        self.ticket_seq += 1
        seq = self.ticket_seq
        tid = f"T{seq:06d}"
        ticket = {
            "ok": True,
            "ticket_id": tid,
            "id": seq,
            "ticket_no": tid,
            "order_no": tid,
            "number": tid,
            "seed": si,
            "seed_raw": seed if isinstance(seed, (str, int, float)) else si,
            "pair": [u, v],
            "models": [u, v],
            "selected_pair": [u, v],
            "chosen_pair": [u, v],
            "std": std,
            "score_diff_std": std,
            "max_std": std,
            "seat_bit": bit,
            "left_model": left_model,
            "right_model": right_model,
            "left": left_label,
            "right": right_label,
            "left_label": left_label,
            "right_label": right_label,
            "label_map": mapping,
            "anonymized": mapping,
            "mapping": mapping,
            "players": [{"label": left_label, "model": left_model, "seat": "left"},
                        {"label": right_label, "model": right_model, "seat": "right"}],
            "contestants": [left_label, right_label],
            "labels": [left_label, right_label],
            "blind_view": {"ticket_id": tid, "seed": si,
                           "left": left_label, "right": right_label,
                           "contestants": [left_label, right_label]},
            "status": "open",
            "reveal": None,
            "void_reason": None,
            "created_seq": seq,
            "created_at": time.time(),
        }
        self.tickets[tid] = ticket
        self.tickets[str(seq)] = ticket
        return ticket

    def get_ticket(self, tid):
        with self.lock:
            t = self.tickets.get(str(tid))
            if t is None:
                raise ApiError(404, "ticket_not_found", f"ticket {tid!r} not found")
            return t

    def list_tickets(self, status=None):
        with self.lock:
            out = [t for k, t in self.tickets.items() if isinstance(k, str) and k.startswith("T")]
            if status:
                out = [t for t in out if t["status"] == str(status)]
            return out

    def _resolve_winner(self, ticket, winner):
        if isinstance(winner, dict):
            winner = pick_key(winner, ("label", "model", "name", "id", "side", "winner"), None)
        if winner is None:
            raise ApiError(400, "invalid_winner", "winner is required")
        w = str(winner).strip()
        wl = w.lower()
        lm, rm = ticket["left_model"], ticket["right_model"]
        ll, rl = ticket["left_label"], ticket["right_label"]
        # anon labels first (case-insensitive)
        if w == ll or wl == ll.lower():
            return ll, lm, 1
        if w == rl or wl == rl.lower():
            return rl, rm, 0
        if wl in ("left", "l", "home", "0", "red", "zuo", "左", "左方", "左侧", "左席"):
            return ll, lm, 1
        if wl in ("right", "r", "away", "1", "blue", "you", "右", "右方", "右侧", "右席"):
            return rl, rm, 0
        if w == lm or wl == lm.lower():
            return ll, lm, 1
        if w == rm or wl == rm.lower():
            return rl, rm, 0
        raise ApiError(400, "invalid_winner",
                       f"winner {winner!r} is not one of {[ll, rl, lm, rm, 'left', 'right']}")

    def reveal(self, tid, winner, round_raw):
        if round_raw is None or str(round_raw).strip() == "":
            raise ApiError(400, "round_required", "reveal requires the round number")
        rid = str(round_raw)
        with self.lock:
            ticket = self.get_ticket(tid)
            if ticket["status"] == "revealed":
                raise ApiError(409, "ticket_already_revealed",
                               f"ticket {ticket['ticket_id']} was already revealed; state preserved")
            if ticket["status"] == "voided":
                raise ApiError(409, "ticket_voided",
                               f"ticket {ticket['ticket_id']} was voided; state preserved")
            label, win_model, y = self._resolve_winner(ticket, winner)
            lname, rname = ticket["left_model"], ticket["right_model"]
            if y == 0:
                # winner is the right-seat model: record oriented seats as stored
                pass
            li, ri = self.mid(lname), self.mid(rname)
            k = cell_key(li, ri, y)
            rc = self.rounds.get(rid)
            if rc is None:
                rc = {"cells": {}}
                self.rounds[rid] = rc
            rc["cells"][k] = rc["cells"].get(k, 0.0) + 1.0   # blind reveal w=1
            self.global_cells[k] = self.global_cells.get(k, 0.0) + 1.0
            self.game_units += 1.0
            ticket["status"] = "revealed"
            ticket["reveal"] = {
                "winner_input": winner if isinstance(winner, (str, int, float)) else str(winner),
                "winner_label": label,
                "winner_model": win_model,
                "round": rid,
                "weight": 1.0,
                "y": y,
                "cell_key": k,
                "recorded_left": lname,
                "recorded_right": rname,
            }
            # A gate-dispatched ticket is revealed into BOTH the global model
            # (above) and the gate's own LLR ledger (one weight-1 trial of the
            # bound candidate against the baseline, seat-oriented).
            gid = ticket.get("gate_id")
            if gid is not None:
                gate = self.gates.get(str(gid))
                if gate is not None:
                    cand = ticket.get("gate_candidate")
                    base = ticket.get("gate_baseline")
                    if cand and base and {lname, rname} == {cand, base}:
                        if lname == cand:
                            sign, won = 1, y
                        else:
                            sign, won = -1, 1 - y
                        rec = {"ticket_id": ticket["ticket_id"], "round": rid,
                               "candidate": cand, "baseline": base,
                               "sign": sign, "won": won, "w": 1.0}
                        gate["reveals"].append(rec)
                        gk = (cand, sign, won)
                        gate["reveal_cells"][gk] = gate["reveal_cells"].get(gk, 0.0) + 1.0
            return ticket, {"round": rid, "left": lname, "right": rname,
                            "y": y, "w": 1.0, "cell": [lname, rname, y]}

    def void_ticket(self, tid, reason=None):
        with self.lock:
            ticket = self.get_ticket(tid)
            if ticket["status"] == "revealed":
                raise ApiError(409, "ticket_already_revealed",
                               f"ticket {ticket['ticket_id']} already revealed; cannot void")
            if ticket["status"] == "voided":
                raise ApiError(409, "ticket_already_voided",
                               f"ticket {ticket['ticket_id']} already voided; state preserved")
            ticket["status"] = "voided"
            ticket["void_reason"] = str(reason) if reason is not None else "voided by operator"
            return ticket

    # -- sequential release gates ------------------------------------------- #
    def _find_gate(self, gid_raw):
        gid = "" if gid_raw is None else str(gid_raw)
        gate = self.gates.get(gid)
        if gate is None and re.fullmatch(r"[Gg]?0*(\d+)", gid):
            num = int(re.fullmatch(r"[Gg]?0*(\d+)", gid).group(1))
            gate = self.gates.get(f"G{num:06d}")
        if gate is None:
            raise ApiError(404, "gate_not_found", f"gate {gid!r} not found")
        return gate

    def bind_gate(self, baseline, candidates, delta, tau, gid_raw=None):
        """Validate everything first; only commit once the whole bind is legal."""
        with self.lock:
            bn = normalize_name(baseline)
            if not bn:
                raise ApiError(400, "invalid_baseline", "baseline model name is required")
            if bn not in self.models:
                raise ApiError(404, "baseline_not_registered",
                               f"baseline {bn!r} is not on the registered roster; "
                               f"register it with POST /api/models first")
            if isinstance(candidates, str):
                candidates = [x for x in re.split(r"[,，;；\s]+", candidates) if x.strip()]
            if not isinstance(candidates, (list, tuple)) or not candidates:
                raise ApiError(400, "invalid_candidates",
                               "candidates must be a non-empty list of distinct model names")
            cands, seen = [], set()
            for c in candidates:
                if isinstance(c, dict):
                    c = pick_key(c, ("name", "model", "candidate", "id", "candidate_name"), None)
                cn = normalize_name(c)
                if not cn:
                    raise ApiError(400, "invalid_candidate", "candidate name must be non-empty")
                if cn == bn:
                    raise ApiError(400, "invalid_candidates",
                                   f"candidate {cn!r} must be distinct from baseline {bn!r}")
                if cn in seen:
                    raise ApiError(400, "duplicate_candidate",
                                   f"candidates must be mutually distinct; duplicate {cn!r}")
                seen.add(cn)
                cands.append(cn)
            try:
                dv = as_float(delta)
                tv = as_float(tau)
            except (ValueError, TypeError):
                raise ApiError(400, "invalid_gate_param", "delta and tau must be finite numbers")
            if not math.isfinite(dv) or dv <= 0.0:
                raise ApiError(400, "invalid_delta",
                               "delta (positive debiased score gap over baseline) must be a "
                               "positive finite number")
            if not math.isfinite(tv) or tv <= 0.0:
                raise ApiError(400, "invalid_tau",
                               "tau (positive LLR decision threshold) must be a positive finite number")
            gid = None
            if gid_raw is not None and str(gid_raw).strip():
                gid = str(gid_raw).strip()
                if gid in self.gates:
                    raise ApiError(409, "gate_exists", f"gate {gid!r} already exists")
            if gid is None:
                self.gate_seq += 1
                gid = f"G{self.gate_seq:06d}"
                while gid in self.gates:
                    self.gate_seq += 1
                    gid = f"G{self.gate_seq:06d}"
            # Bound candidates are ensured on the roster so later reveals enter
            # the global MAP and pair statistics like any registered model.
            self.register(cands)
            gate = {
                "id": gid,
                "baseline": bn,
                "candidates": cands,
                "delta": dv,
                "tau": tv,
                "rounds": OrderedDict(),
                "retired": set(),
                "reveals": [],
                "reveal_cells": {},
                "ticket_ids": [],
                "created_at": time.time(),
            }
            self.gates[gid] = gate
            return gate

    def delete_gate(self, gid_raw):
        with self.lock:
            gate = self._find_gate(gid_raw)
            self.gates.pop(gate["id"], None)
            return gate["id"]

    def global_gamma(self):
        """MAP left-seat bias of the GLOBAL model; 0 when no model/evidence."""
        with self.lock:
            names = list(self.models.keys())
            n = len(names)
            if n == 0:
                return 0.0
            obs = []
            for k, w in self.global_cells.items():
                li, ri, y = decode_key(k)
                obs.append((li, ri, y, w))
            p = fit_map(obs, self.lam, n + 1)
            return p[n]

    def gate_payload(self, gate, gamma=None, ev=None):
        with self.lock:
            if gamma is None:
                gamma = self.global_gamma()
            if ev is None:
                ev = gate_evaluate(gate, gamma)
            tickets = []
            for tid in gate.get("ticket_ids", []):
                t = self.tickets.get(tid) or self.tickets.get(str(tid))
                if t is None:
                    continue
                tickets.append({
                    "ticket_id": t["ticket_id"], "id": t.get("id"),
                    "status": t["status"], "seed": t.get("seed"),
                    "pair": t["pair"], "left_model": t["left_model"],
                    "right_model": t["right_model"],
                    "left_label": t["left_label"], "right_label": t["right_label"],
                    "label_map": t.get("label_map"),
                    "candidate": t.get("gate_candidate"),
                    "baseline": t.get("gate_baseline"),
                    "reveal": t.get("reveal"), "void_reason": t.get("void_reason"),
                    "created_seq": t.get("created_seq"),
                })
            return {
                "ok": True,
                "gate_id": gate["id"], "id": gate["id"], "gid": gate["id"],
                "gate": gate["id"], "gate_ref": gate["id"],
                "baseline": gate["baseline"], "base": gate["baseline"],
                "baseline_model": gate["baseline"],
                "candidates": list(gate["candidates"]),
                "candidate_names": list(gate["candidates"]),
                "delta": gate["delta"], "δ": gate["delta"],
                "tau": gate["tau"], "τ": gate["tau"],
                "lambda": self.lam, "precision": self.lam,
                "gamma": gamma, "global_gamma": gamma,
                "gamma_source": "global_map",
                "pass_threshold": gate["tau"], "release_threshold": gate["tau"],
                "eliminate_threshold": -gate["tau"], "reject_threshold": -gate["tau"],
                "evaluation": ev,
                "candidate_evaluations": ev["candidates"],
                "L_map": ev["L_map"], "llr_map": ev["L_map"],
                "decisions": ev["decisions"], "verdicts": ev["decisions"],
                "decisions_zh": {c: GATE_DECISION_ZH[d] for c, d in ev["decisions"].items()},
                "passed_candidates": [q["candidate"] for q in ev["candidates"]
                                      if q["decision"] == GATE_DECISION_PASS],
                "eliminated_candidates": [q["candidate"] for q in ev["candidates"]
                                          if q["decision"] == GATE_DECISION_ELIM],
                "passed": [q["candidate"] for q in ev["candidates"]
                           if q["decision"] == GATE_DECISION_PASS],
                "eliminated": [q["candidate"] for q in ev["candidates"]
                               if q["decision"] == GATE_DECISION_ELIM],
                "selected": ev["selected"],
                "pending": ev["pending"], "dispatchable": ev["dispatchable"],
                "rounds": {rid: {"cells": len(rd["cells"]),
                                 "game_units": sum(rd["cells"].values())}
                           for rid, rd in gate["rounds"].items()},
                "round_count": len(gate["rounds"]),
                "retired_rounds": sorted(gate["retired"]),
                "retired_round_count": len(gate["retired"]),
                "reveal_count": len(gate["reveals"]),
                "ticket_count": len(tickets),
                "tickets": tickets,
                "created_at": gate["created_at"],
            }

    def gate_detail(self, gid_raw):
        with self.lock:
            gate = self._find_gate(gid_raw)
            gamma = self.global_gamma()
            ev = gate_evaluate(gate, gamma)
            return self.gate_payload(gate, gamma, ev)

    def list_gates(self):
        with self.lock:
            out = []
            for gate in self.gates.values():
                gamma = self.global_gamma()
                ev = gate_evaluate(gate, gamma)
                out.append({
                    "ok": True, "gate_id": gate["id"], "id": gate["id"],
                    "baseline": gate["baseline"], "candidates": list(gate["candidates"]),
                    "delta": gate["delta"], "tau": gate["tau"], "gamma": gamma,
                    "selected": ev["selected"], "decisions": ev["decisions"],
                    "L_map": ev["L_map"], "round_count": len(gate["rounds"]),
                    "ticket_count": len(gate["ticket_ids"]),
                })
            return {"ok": True, "gates": out, "gate_count": len(out)}

    def _plan_gate_batch(self, gate, rid_raw, entries):
        rid = "" if rid_raw is None else str(rid_raw)
        if not rid:
            raise ApiError(400, "round_required", "gate trial batch needs a round id")
        if rid in gate["retired"]:
            raise ApiError(409, "gate_round_retired",
                           f"gate round {rid!r} was withdrawn/voided and is permanently excluded")
        if not isinstance(entries, list) or not entries:
            raise ApiError(400, "empty_import", "gate trial entries must be a non-empty list")
        pending = {}
        count = 0
        units = 0.0
        # Parse and aggregate the whole batch before touching committed state.
        for e in entries:
            for cand, sign, won, w in iter_gate_cells(e, gate):
                key = (cand, sign, won)
                pending[key] = pending.get(key, 0.0) + w
                units += w
                count += 1
        return rid, pending, count, units

    def write_gate_trials(self, gid_raw, rid_raw, entries):
        with self.lock:
            gate = self._find_gate(gid_raw)
            rid, pending, count, units = self._plan_gate_batch(gate, rid_raw, entries)
            rc = gate["rounds"].get(rid)
            if rc is None:
                rc = {"cells": {}}
                gate["rounds"][rid] = rc
            for key, w in pending.items():
                rc["cells"][key] = rc["cells"].get(key, 0.0) + w
            payload = self.gate_payload(gate)
            return {"ok": True, "gate_id": gate["id"], "round": rid,
                    "imported": count, "trial_units": units, "game_units": units,
                    "cells": len(pending), "gamma": payload["gamma"],
                    "evaluation": payload["evaluation"], "gate": payload}

    def write_gate_batches(self, gid_raw, batches):
        with self.lock:
            gate = self._find_gate(gid_raw)
            if not isinstance(batches, list) or not batches:
                raise ApiError(400, "invalid_batch", "batches must be a non-empty list")
            plan = []
            for b in batches:
                if not isinstance(b, dict):
                    raise ApiError(400, "invalid_batch", "each gate batch must be an object")
                rid = pick_key(b, ROUND_KEYS + ("batch", "batch_id", "bid", "批次", "批"), None)
                ents = pick_key(b, GATE_TRIAL_KEYS, None)
                if ents is None and isinstance(b.get("entries"), list):
                    ents = b["entries"]
                plan.append(self._plan_gate_batch(gate, rid, ents))
            results = []
            for rid, pending, count, units in plan:
                rc = gate["rounds"].get(rid)
                if rc is None:
                    rc = {"cells": {}}
                    gate["rounds"][rid] = rc
                for key, w in pending.items():
                    rc["cells"][key] = rc["cells"].get(key, 0.0) + w
                results.append({"round": rid, "imported": count,
                                "trial_units": units, "game_units": units,
                                "cells": len(pending)})
            payload = self.gate_payload(gate)
            return {"ok": True, "gate_id": gate["id"], "rounds": results,
                    "batches": results, "gamma": payload["gamma"],
                    "evaluation": payload["evaluation"], "gate": payload}

    def withdraw_gate_round(self, gid_raw, rid_raw):
        with self.lock:
            gate = self._find_gate(gid_raw)
            rid = str(rid_raw)
            rd = gate["rounds"].get(rid)
            if rd is None:
                raise ApiError(404, "gate_round_not_found",
                               f"gate {gate['id']} has no trial round {rid!r}")
            gate["rounds"].pop(rid)
            gate["retired"].add(rid)  # permanently excluded; same id can never revive it
            removed_cells = len(rd["cells"])
            removed_units = sum(rd["cells"].values())
            payload = self.gate_payload(gate)
            return {"ok": True, "gate_id": gate["id"], "withdrawn_round": rid,
                    "removed_cells": removed_cells, "removed_game_units": removed_units,
                    "remaining_rounds": len(gate["rounds"]),
                    "retired_rounds": sorted(gate["retired"]),
                    "gamma": payload["gamma"], "evaluation": payload["evaluation"],
                    "gate": payload}

    def gate_dispatch(self, gid_raw, seed=None):
        """Select the top pending candidate and mint a balanced blind ticket
        against the gate baseline."""
        with self.lock:
            gate = self._find_gate(gid_raw)
            gamma = self.global_gamma()
            ev = gate_evaluate(gate, gamma)
            cand = ev["selected"]
            if cand is None:
                raise ApiError(409, "no_dispatchable_candidate",
                               f"gate {gate['id']}: every bound candidate is decided "
                               f"(passed/eliminated); no pending candidate to dispatch",
                               extra={"gate_id": gate["id"], "gate": self.gate_payload(gate, gamma, ev),
                                      "evaluation": ev})
            base = gate["baseline"]
            u, v = sorted([base, cand])
            ticket = self._make_ticket(u, v, seed=seed, std=None)
            ticket["gate_id"] = gate["id"]
            ticket["gate"] = gate["id"]
            ticket["gate_ref"] = gate["id"]
            ticket["gate_candidate"] = cand
            ticket["gate_baseline"] = base
            ticket["gate_pair"] = [base, cand]
            gate["ticket_ids"].append(ticket["ticket_id"])
            payload = self.gate_payload(gate, gamma, ev)
            return ticket, ev, payload


STORE = Store()


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
INDEX_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>GSB Double-Blind Match API</title></head><body>
<h1>GSB 双盲对阵 API</h1>
<p>Pure-stdlib Python service. JSON over HTTP.</p>
<ul>
<li>GET  /health</li>
<li>POST /api/models  {"names":["a","b","c"],"lambda":1}</li>
<li>PUT  /api/config  {"lambda":1}</li>
<li>POST /api/import  {"round":"r1","matches":[{"left":"a","right":"b","left_wins":4}, ...]}</li>
<li>POST /api/withdraw {"round":"r2"}  (or DELETE /api/rounds/r2)</li>
<li>GET  /api/estimate  (theta, gamma, debiased win rates, score-diff std)</li>
<li>POST /api/blind/orders  (optional {"seed": 123})</li>
<li>POST /api/blind/orders/T000001/reveal {"winner":"A","round":"r3"}</li>
<li>POST /api/blind/orders/T000001/void</li>
<li>POST /api/gates  {"baseline":"c","candidates":["d","e","f"],"delta":32,"tau":5.84}</li>
<li>POST /api/gates/{id}/trials  {"round":"b1","matches":[...]}  (gate-only trials)</li>
<li>POST /api/gates/{id}/dispatch  (max |L| pending -> balanced blind ticket vs baseline)</li>
<li>POST /api/gates/{id}/orders/{tid}/reveal  {"winner":"e","round":"r1"}  (global + gate)</li>
<li>POST /api/gates/{id}/withdraw  {"round":"b2"}</li>
<li>POST /api/reset</li>
</ul></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "GSBBlindAPI/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        try:
            print("[%s] %s" % (time.strftime("%H:%M:%S"), fmt % args), flush=True)
        except Exception:
            pass

    # -- helpers ------------------------------------------------------------- #
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type,X-Round,X-Round-Id")

    def send_json(self, obj, status=200):
        body = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_html(self, html, status=200):
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        if n > MAX_BODY:
            raise ApiError(413, "body_too_large", f"body exceeds {MAX_BODY} bytes")
        raw = self.rfile.read(n)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ApiError(400, "invalid_json", f"request body is not valid JSON: {e}")
        if data is None:
            return {}
        return data

    def options(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- main dispatch ------------------------------------------------------- #
    def handle_one(self, method):
        try:
            parts = urlsplit(self.path)
            path = unquote(parts.path)
            query = parse_qs(parts.query)
            qget = lambda k, d=None: query.get(k, [d])[0] if query.get(k) else d
            body = {}
            if method in ("POST", "PUT", "PATCH"):
                body = self.read_body()
            self.route(method, path, qget, body)
        except ApiError as e:            self.send_json({"ok": False, "error": e.code, "message": e.message, **e.extra}, e.status)
        except SingularMatrix as e:
            self.send_json({"ok": False, "error": "numerical_error", "message": str(e)}, 500)
        except Exception as e:  # never crash the server on a bad request
            import traceback
            traceback.print_exc()
            try:
                self.send_json({"ok": False, "error": "internal_error", "message": str(e)}, 500)
            except Exception:
                pass

    def do_GET(self):
        self.handle_one("GET")

    def do_POST(self):
        self.handle_one("POST")

    def do_PUT(self):
        self.handle_one("PUT")

    def do_DELETE(self):
        self.handle_one("DELETE")

    def do_OPTIONS(self):
        self.options()

    # -- routing ------------------------------------------------------------- #
    def route(self, method, path, qget, body):
        p = path.rstrip("/") or "/"
        # common API-prefix conventions
        if p.startswith("/api/v1/"):
            p = "/api/" + p[len("/api/v1/"):]
        elif p.startswith("/v1/"):
            p = "/api/" + p[len("/v1/"):]
        b = body if isinstance(body, dict) else {}
        raw_body = body

        def round_from(*extra):
            for src in (b,):
                v = pick_key(src, ROUND_KEYS, None)
                if v is not None:
                    return str(v)
            v = qget("round") or qget("round_id") or qget("round_no")
            if v:
                return str(v)
            v = self.headers.get("X-Round") or self.headers.get("X-Round-Id")
            if v:
                return str(v)
            for x in extra:
                if x is not None:
                    return str(x)
            return None

        # health / index ---------------------------------------------------- #
        if p in ("/health", "/healthz", "/ping", "/api/health", "/_health"):
            est = None
            try:
                est = STORE.estimate()
            except Exception:
                pass
            self.send_json({"ok": True, "status": "healthy", "service": "gsb-blind-api",
                            "time": time.time(), "models": len(STORE.models),
                            "rounds": len(STORE.rounds), "tickets": len(STORE.tickets) and
                            len([t for k, t in STORE.tickets.items() if k.startswith("T")]),
                            "lambda": STORE.lam})
            return
        if p in ("/", "/index", "/api") and method == "GET":
            if (self.headers.get("Accept") or "").startswith("application/json"):
                self.send_json({"ok": True, "service": "gsb-blind-api", "endpoints": ENDPOINT_LIST})
            else:
                self.send_html(INDEX_HTML)
            return
        if p == "/openapi.json":
            self.send_json({"openapi": "3.0.0", "info": {"title": "GSB Blind API", "version": "1.0"},
                            "paths": ENDPOINT_LIST})
            return

        # config / lambda ---------------------------------------------------- #
        if p in ("/api/config", "/config", "/api/lambda", "/lambda", "/api/settings",
                 "/settings", "/api/hyperparameters", "/api/precision"):
            if method == "GET":
                self.send_json({"ok": True, "lambda": STORE.lam, "precision": STORE.lam,
                                "prior_variance": 1.0 / STORE.lam})
                return
            lam = pick_key(b, ("lambda", "lam", "precision", "prior_precision", "lambda_", "λ"), None)
            if lam is None:
                lam = qget("lambda") or qget("lam")
            lv = STORE.set_lambda(lam)
            self.send_json({"ok": True, "lambda": lv, "precision": lv})
            return

        # models ------------------------------------------------------------- #
        m = re.fullmatch(r"/api/models/([^/]+)", p) or re.fullmatch(r"/models/([^/]+)", p)
        if m and method in ("POST", "PUT"):
            name = unquote(m.group(1))
            names = [name]
            if isinstance(b, dict) and pick_key(b, ("names", "models"), None) is not None:
                names = self._names_from_body(b)
            alln, created, existed, lam = STORE.register(names, self._lam_from_body(b))
            self.send_json({"ok": True, "models": alln, "created": created, "existed": existed, "lambda": lam})
            return
        if p in ("/api/models", "/models", "/api/register", "/register", "/api/models/register"):
            if method == "GET":
                self.send_json({"ok": True, "models": list(STORE.models.keys()),
                                "lambda": STORE.lam, "count": len(STORE.models)})
                return
            if method in ("POST", "PUT"):
                names = self._names_from_body(b)
                lam = self._lam_from_body(b)
                alln, created, existed, lv = STORE.register(names, lam)
                self.send_json({"ok": True, "models": alln, "created": created,
                                "existed": existed, "lambda": lv})
                return

        # reset -------------------------------------------------------------- #
        if p in ("/api/reset", "/reset", "/api/admin/reset", "/admin/reset",
                 "/api/state/reset", "/api/reset-state"):
            if method in ("POST", "DELETE", "PUT"):
                STORE.reset()
                self.send_json({"ok": True, "reset": True, "lambda": STORE.lam})
                return
        if p in ("/api/state", "/state") and method == "DELETE":
            STORE.reset()
            self.send_json({"ok": True, "reset": True})
            return

        # import ------------------------------------------------------------- #
        if p in ("/api/import", "/import", "/api/matches", "/matches",
                 "/api/matches/import", "/api/rounds/import", "/api/rounds", "/rounds",
                 "/api/batch", "/batch", "/api/upload", "/api/games", "/games"):
            if method == "GET":
                self.send_json({"ok": True, "rounds": self._rounds_summary()})
                return
            if method in ("POST", "PUT"):
                self._handle_import_body(b, qget, round_from, raw_body)
                return

        m = re.fullmatch(r"(?:/api)?/rounds/([^/]+)/(matches|import|games)", p)
        if m and method in ("POST", "PUT"):
            rid = unquote(m.group(1))
            self._handle_import_body(b, qget, lambda: rid, raw_body)
            return
        m = re.fullmatch(r"(?:/api)?/rounds/([^/]+)", p)
        if m:
            rid = unquote(m.group(1))
            if method == "DELETE":
                res = STORE.withdraw_round(rid)
                res["estimate"] = STORE.estimate()
                self.send_json(res, 200)
                return
            if method == "GET":
                with STORE.lock:
                    rd = STORE.rounds.get(rid)
                if rd is None:
                    raise ApiError(404, "round_not_found", f"round {rid!r} not found")
                self.send_json({"ok": True, "round": rid,
                                "cells": {str(k): v for k, v in rd["cells"].items()},
                                "cell_count": len(rd["cells"])})
                return
            if method in ("POST", "PUT"):
                self._handle_import_body(b, qget, lambda: rid, raw_body)
                return

        # withdraw ----------------------------------------------------------- #
        if p in ("/api/withdraw", "/withdraw", "/api/rounds/withdraw", "/api/round/withdraw"):
            if method in ("POST", "DELETE"):
                rid = pick_key(b, ("round", "round_id", "round_no", "round_number", "id", "round"), None)
                if rid is None:
                    rid = qget("round") or qget("round_id")
                res = STORE.withdraw_round(rid)
                res["estimate"] = STORE.estimate()
                self.send_json(res)
                return

        # estimate ----------------------------------------------------------- #
        if p in ("/api/estimate", "/estimate", "/api/posterior", "/posterior", "/api/state",
                 "/state", "/api/snapshot", "/snapshot", "/api/result", "/result",
                 "/api/results", "/results", "/api/ranking", "/ranking", "/api/analysis",
                 "/api/overview", "/overview", "/api/model-state", "/model-state"):
            est = STORE.estimate()
            self._maybe_pair_query(est, qget)
            self.send_json(est)
            return
        if p in ("/api/pairs", "/pairs", "/api/pair", "/pair"):
            est = STORE.estimate()
            self._maybe_pair_query(est, qget)
            if (qget("left") and qget("right")) or qget("pair"):
                self.send_json({"ok": True, "pair": est.get("pair_detail"), "all_pairs": est["pairs"]})
            else:
                self.send_json({"ok": True, "pairs": est["pairs"],
                                "max_std_pair": est["max_std_pair"],
                                "theta": est["theta"], "gamma": est["gamma"],
                                "lambda": est["lambda"]})
            return

        # blind seat-only helper --------------------------------------------- #
        if p in ("/api/blind/seat", "/api/seat", "/seat", "/api/blind/assign",
                 "/api/assign", "/api/seat-assign"):
            seed = pick_key(b, ("seed",), None) if method in ("POST", "PUT") else qget("seed")
            pair = pick_key(b, ("pair", "models", "contestants"), None) if method in ("POST", "PUT") else qget("pair")
            q, _ = STORE.choose_pair(pair)
            u, v = q["pair"]
            si = seed_to_int(seed)
            bit, lbit, _ = seat_bits(si, u, v, STORE.salt)
            lm, rm = (u, v) if bit == 0 else (v, u)
            labels = ("A", "B") if lbit == 0 else ("B", "A")
            self.send_json({"ok": True, "seed": si, "pair": [u, v], "seat_bit": bit,
                            "left_model": lm, "right_model": rm,
                            "left_label": labels[0], "right_label": labels[1],
                            "label_map": {labels[0]: lm, labels[1]: rm}, "std": q["std"]})
            return

        # blind dispatch ----------------------------------------------------- #
        if p in ("/api/blind/orders", "/api/blind/dispatch", "/api/dispatch", "/dispatch",
                 "/api/orders", "/orders", "/api/tickets", "/tickets", "/api/blind",
                 "/blind", "/api/blind/order", "/blind/order", "/api/blind/tickets"):
            if method == "GET":
                self.send_json({"ok": True, "tickets": STORE.list_tickets(qget("status")),
                                "count": len(STORE.list_tickets(qget("status")))})
                return
            if method in ("POST", "PUT"):
                gid = pick_key(b, ("gate_id", "gate", "gid", "gate_ref"), None)
                if gid is None:
                    gid = qget("gate_id") or qget("gate")
                if gid:
                    self._handle_gate_dispatch(str(gid), b, qget)
                    return
                seed = pick_key(b, ("seed", "seed_value"), None)
                forced = pick_key(b, ("pair", "models", "contestants", "selected_pair"), None)
                t = STORE.dispatch(seed=seed, forced_pair=forced)
                self.send_json(t, 200)
                return

        # ticket item / actions --------------------------------------------- #
        m = re.fullmatch(r"(?:/api)?/blind/orders/([^/]+)/(reveal|void|cancel|vote|submit)", p)
        if m:
            tid, action = unquote(m.group(1)), m.group(2)
            self._ticket_action(tid, action, b, qget, method)
            return
        m = re.fullmatch(r"(?:/api)?/(?:orders|tickets)/([^/]+)/(reveal|void|cancel|vote|submit)", p)
        if m:
            tid, action = unquote(m.group(1)), m.group(2)
            self._ticket_action(tid, action, b, qget, method)
            return
        m = re.fullmatch(r"(?:/api)?/blind/([^/]+)/(reveal|void|cancel)", p)
        if m:
            tid, action = unquote(m.group(1)), m.group(2)
            self._ticket_action(tid, action, b, qget, method)
            return
        m = re.fullmatch(r"(?:/api)?/blind/orders/([^/]+)", p) or \
            re.fullmatch(r"(?:/api)?/(?:orders|tickets)/([^/]+)", p)
        if m:
            tid = unquote(m.group(1))
            if method == "GET":
                self.send_json({"ok": True, "ticket": STORE.get_ticket(tid)})
                return
            if method == "DELETE":
                t = STORE.void_ticket(tid)
                self.send_json({"ok": True, "ticket": t})
                return

        # action-style aliases with ticket id in body ----------------------- #
        if p in ("/api/blind/reveal", "/blind/reveal", "/api/ticket/reveal", "/ticket/reveal"):
            tid = pick_key(b, ("ticket_id", "ticket", "order_id", "id", "ticket_no", "order_no"), None)
            self._ticket_action(str(tid), "reveal", b, qget, method)
            return
        if p in ("/api/blind/void", "/blind/void", "/api/ticket/void", "/ticket/void"):
            tid = pick_key(b, ("ticket_id", "ticket", "order_id", "id", "ticket_no", "order_no"), None)
            self._ticket_action(str(tid), "void", b, qget, method)
            return

        # ================== sequential double-blind release gate ============= #
        if p in ("/api/gates", "/api/gate", "/gates", "/gate",
                 "/api/gates/bind", "/api/gate/bind", "/api/gates/create",
                 "/api/gate/create", "/api/gates/new", "/api/gate/new",
                 "/api/sequential-gates", "/api/sequential_gates",
                 "/api/sequential-gate", "/api/release-gates",
                 "/api/llr-gates", "/api/llr_gates", "/api/llr-gate",
                 "/api/门禁"):
            if method == "GET":
                self.send_json(STORE.list_gates())
                return
            if method in ("POST", "PUT"):
                self._handle_gate_bind(b, raw_body)
                return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)", p)
        if m:
            gid = unquote(m.group(1))
            if method == "GET":
                self.send_json(STORE.gate_detail(gid))
                return
            if method == "DELETE":
                deleted = STORE.delete_gate(gid)
                self.send_json({"ok": True, "deleted_gate": deleted})
                return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(status|evaluation|evaluate|eval|"
                         r"state|decision|llr|likelihood|report|summary|view|score|"
                         r"result|results|metrics|numbers|lr|candidates|verdicts)", p)
        if m and method == "GET":
            self.send_json(STORE.gate_detail(unquote(m.group(1))))
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(trials|trial|rounds|round|"
                         r"batches|batch|import|"
                         r"matches|match|entries|entry|observations|observation|"
                         r"tests|test|probes|write|records|trial-records|试测)", p)
        if m:
            gid = unquote(m.group(1))
            if method == "GET":
                self.send_json({"ok": True, "gate": STORE.gate_detail(gid)})
                return
            if method in ("POST", "PUT"):
                self._handle_gate_trials(gid, b, qget, None, raw_body)
                return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/rounds/([^/]+)/(matches|import|games|trials)", p)
        if m and method in ("POST", "PUT"):
            self._handle_gate_trials(unquote(m.group(1)), b, qget,
                                     unquote(m.group(2)), raw_body)
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/rounds/([^/]+)", p)
        if m:
            gid, rid = unquote(m.group(1)), unquote(m.group(2))
            if method in ("POST", "PUT"):
                self._handle_gate_trials(gid, b, qget, rid, raw_body)
                return
            if method == "DELETE":
                self.send_json(STORE.withdraw_gate_round(gid, rid))
                return
            if method == "GET":
                payload = STORE.gate_detail(gid)
                rd = payload["rounds"].get(rid)
                if rd is None:
                    raise ApiError(404, "gate_round_not_found",
                                   f"gate {gid!r} has no trial round {rid!r}")
                self.send_json({"ok": True, "gate_id": gid, "round": rid, **rd})
                return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/rounds/([^/]+)/(withdraw|withdrawal|revoke)", p)
        if m and method in ("POST", "DELETE"):
            self.send_json(STORE.withdraw_gate_round(unquote(m.group(1)),
                                                     unquote(m.group(2))))
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(withdraw|withdrawal|revoke)", p)
        if m and method in ("POST", "DELETE"):
            gid = unquote(m.group(1))
            rid = pick_key(b, ROUND_KEYS + ("batch", "batch_id", "bid"), None) \
                if isinstance(b, dict) else None
            if rid is None:
                rid = qget("round") or qget("round_id") or qget("batch")
            self.send_json(STORE.withdraw_gate_round(gid, rid))
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(dispatch|assign|assignment|select|"
                         r"seed|choose|next|decide)", p)
        if m and method in ("POST", "PUT"):
            self._handle_gate_dispatch(unquote(m.group(1)), b, qget)
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(orders|tickets|blind/orders|blind/dispatch)", p)
        if m:
            gid = unquote(m.group(1))
            if method == "GET":
                payload = STORE.gate_detail(gid)
                self.send_json({"ok": True, "gate_id": gid, "tickets": payload["tickets"],
                                "count": payload["ticket_count"]})
                return
            if method in ("POST", "PUT"):
                self._handle_gate_dispatch(gid, b, qget)
                return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(?:orders|tickets|blind/orders)/"
                         r"([^/]+)/(reveal|void|cancel|vote|submit)", p)
        if m:
            gid, tid, action = unquote(m.group(1)), unquote(m.group(2)), m.group(3)
            self._handle_gate_ticket_action(gid, tid, action, b, qget, method)
            return

        m = re.fullmatch(r"(?:/api)?/(?:llr-|sequential[-_]|release-)?gates?/([^/]+)/(?:orders|tickets)/([^/]+)", p)
        if m and method == "GET":
            gid, tid = unquote(m.group(1)), unquote(m.group(2))
            tk = STORE.get_ticket(tid)
            if tk.get("gate_id") != gid:
                raise ApiError(404, "gate_order_not_found",
                               f"ticket {tid!r} is not an order of gate {gid!r}")
            self.send_json({"ok": True, "ticket": tk})
            return

        self.send_json({"ok": False, "error": "not_found",
                        "message": f"no route for {method} {p}",
                        "endpoints": ENDPOINT_LIST}, 404)

    # -- body helpers -------------------------------------------------------- #
    def _names_from_body(self, b):
        for key in ("names", "models", "model_names", "model_names_list", "items", "list"):
            v = pick_key(b, (key,), None)
            if v is None:
                continue
            if isinstance(v, str):
                return [x.strip() for x in re.split(r"[,，;；\s]+", v) if x.strip()]
            if isinstance(v, list):
                out = []
                for x in v:
                    if isinstance(x, dict):
                        x = pick_key(x, ("name", "model", "model_name", "id"), None)
                    nm = normalize_name(x)
                    if nm:
                        out.append(nm)
                return out
        v = pick_key(b, ("name", "model", "model_name", "id", "model_id"), None)
        if v is not None:
            return [normalize_name(v)]
        raise ApiError(400, "models_required", "provide {\"names\": [...]} or {\"name\": \"a\"}")

    def _lam_from_body(self, b):
        return pick_key(b, ("lambda", "lam", "precision", "prior_precision", "lambda_", "λ"), None)

    def _rounds_summary(self):
        with STORE.lock:
            return {rid: {"cells": len(rd["cells"]),
                          "game_units": sum(rd["cells"].values())}
                    for rid, rd in STORE.rounds.items()}

    def _handle_import_body(self, b, qget, round_from, raw=None):
        # Gate-aware compatibility: a gate_id/gate reference routes the batch
        # to the gate's baseline-vs-candidate trial ledger (not the global one).
        gid = pick_key(b, ("gate_id", "gate", "gid", "gate_ref"), None) if isinstance(b, dict) else None
        if gid is None:
            gid = qget("gate_id") or qget("gate") or qget("gid")
        if gid:
            self._handle_gate_trials(str(gid), b, qget, None, raw)
            return
        # multi-round envelope
        batches = pick_key(b, BATCH_KEYS, None)
        if isinstance(batches, list) and batches and all(isinstance(x, dict) for x in batches):
            res = STORE.import_many(batches)
            res["estimate"] = STORE.estimate()
            self.send_json(res, 200)
            return
        rid = round_from()
        if rid is None:
            raise ApiError(400, "round_required", "round id is required (path, body.round or ?round=)")
        entries = pick_key(b, ENTRIES_KEYS, None)
        if entries is None and isinstance(raw, list):
            entries = raw
        if entries is None and isinstance(b, list):
            entries = b
        if entries is None:
            # body itself may be a single match object
            if isinstance(b, dict) and (pick_key(b, LEFT_KEYS, None) or pick_key(b, PAIR_KEYS, None)):
                entries = [b]
        if not isinstance(entries, list):
            raise ApiError(400, "empty_import", "body must contain a matches list")
        res = STORE.import_round(rid, entries)
        res["estimate"] = STORE.estimate()
        self.send_json(res, 200)

    def _maybe_pair_query(self, est, qget):
        pair = qget("pair")
        left = qget("left") or qget("left_model")
        right = qget("right") or qget("right_model")
        target = None
        if pair:
            parts = [x for x in re.split(r"[,|\s]+", pair) if x]
            if len(parts) == 2:
                target = sorted(parts)
        elif left and right:
            target = sorted([left, right])
        if target:
            for q in est["pairs"]:
                if q["pair"] == target:
                    est["pair_detail"] = q
                    est["requested_pair"] = target
                    return
            est["pair_detail"] = None
            est["requested_pair"] = target

    def _ticket_action(self, tid, action, b, qget, method):
        if not tid or tid == "None":
            raise ApiError(400, "ticket_required", "ticket id is required")
        if action in ("void", "cancel"):
            reason = pick_key(b, ("reason", "note", "message"), None) if isinstance(b, dict) else None
            t = STORE.void_ticket(tid, reason)
            self.send_json({"ok": True, "action": "void", "ticket": t})
            return
        # reveal / vote / submit
        winner = None
        round_raw = None
        if isinstance(b, dict):
            winner = pick_key(b, ("winner", "choice", "vote", "selected", "pick", "winner_label",
                                  "winner_side", "side", "result", "outcome"), None)
            round_raw = pick_key(b, ("round", "round_id", "round_no", "round_number",
                                     "round_index", "r", "轮", "轮号"), None)
        if winner is None:
            winner = qget("winner") or qget("choice")
        if round_raw is None:
            round_raw = qget("round") or qget("round_id")
        t, record = STORE.reveal(tid, winner, round_raw)
        est = STORE.estimate()
        pair_stat = None
        for q in est["pairs"]:
            if q["pair"] == sorted([t["left_model"], t["right_model"]]):
                pair_stat = q
                break
        self.send_json({"ok": True, "action": "reveal", "ticket": t,
                        "record": record, "pair_stat": pair_stat,
                        "estimate": {"theta": est["theta"], "gamma": est["gamma"],
                                     "lambda": est["lambda"],
                                     "win_rates": est["win_rates"], "stds": est["stds"],
                                     "max_std_pair": est["max_std_pair"]}}, 200)

    # -- gate request helpers ------------------------------------------------ #
    def _gate_candidates_from_body(self, b):
        v = pick_key(b, CANDIDATE_KEYS, None) if isinstance(b, dict) else None
        if v is None:
            raise ApiError(400, "candidates_required",
                           "provide {\"baseline\": <registered name>, "
                           "\"candidates\": [distinct names], \"delta\": >0, \"tau\": >0}")
        if isinstance(v, str):
            return [x.strip() for x in re.split(r"[,，;；\s]+", v) if x.strip()]
        if isinstance(v, (list, tuple)):
            out = []
            for x in v:
                if isinstance(x, dict):
                    x = pick_key(x, ("name", "model", "candidate", "id", "candidate_name"), None)
                nm = normalize_name(x)
                if nm:
                    out.append(nm)
            return out
        raise ApiError(400, "invalid_candidates", "candidates must be a list of names")

    def _handle_gate_bind(self, b, raw):
        # Positional shorthand: [baseline, candidates, delta, tau, (gate_id?)]
        if isinstance(raw, list) and len(raw) >= 4 and isinstance(raw[0], str):
            baseline, cands, delta, tau = raw[0], raw[1], raw[2], raw[3]
            gid = raw[4] if len(raw) > 4 else None
        else:
            gid = pick_key(b, GATE_ID_KEYS, None) if isinstance(b, dict) else None
            baseline = pick_key(b, BASELINE_KEYS, None) if isinstance(b, dict) else None
            cands = self._gate_candidates_from_body(b)
            delta = pick_key(b, DELTA_KEYS, None) if isinstance(b, dict) else None
            tau = pick_key(b, TAU_KEYS, None) if isinstance(b, dict) else None
        gate = STORE.bind_gate(baseline, cands, delta, tau, gid)
        self.send_json(STORE.gate_detail(gate["id"]), 200)

    def _handle_gate_trials(self, gid, b, qget, rid_path, raw):
        batches = pick_key(b, GATE_BATCH_KEYS, None) if isinstance(b, dict) else None
        if isinstance(batches, list) and batches and all(isinstance(x, dict) for x in batches):
            self.send_json(STORE.write_gate_batches(gid, batches), 200)
            return
        rid = rid_path
        if rid is None and isinstance(b, dict):
            rid = pick_key(b, ROUND_KEYS + ("batch", "batch_id", "bid", "批次", "批"), None)
        if rid is None:
            rid = qget("round") or qget("round_id") or qget("batch")
        entries = pick_key(b, GATE_TRIAL_KEYS, None) if isinstance(b, dict) else None
        if entries is None and isinstance(raw, list):
            entries = raw
        if entries is None and isinstance(b, list):
            entries = b
        if entries is None and isinstance(b, dict) and (
                pick_key(b, LEFT_KEYS, None) or pick_key(b, PAIR_KEYS, None)
                or pick_key(b, GATE_CANDIDATE_FIELD_KEYS, None)):
            entries = [b]
        self.send_json(STORE.write_gate_trials(gid, rid, entries), 200)

    def _handle_gate_dispatch(self, gid, b, qget):
        seed = None
        if isinstance(b, dict):
            seed = pick_key(b, ("seed", "seed_value", "seed_id", "seed_no"), None)
        if seed is None:
            seed = qget("seed")
        ticket, ev, payload = STORE.gate_dispatch(gid, seed)
        out = dict(ticket)
        out.update({"gate_id": gid,
                    "gate_candidate": ticket.get("gate_candidate"),
                    "gate_baseline": ticket.get("gate_baseline"),
                    "selected": ev["selected"],
                    "evaluation": ev,
                    "gate": payload})
        self.send_json(out, 200)

    def _handle_gate_ticket_action(self, gid, tid, action, b, qget, method):
        if not tid or tid == "None":
            raise ApiError(400, "ticket_required", "ticket id is required")
        tk = STORE.get_ticket(tid)
        if tk.get("gate_id") != gid:
            raise ApiError(404, "gate_order_not_found",
                           f"ticket {tid!r} is not an order of gate {gid!r}")
        if action in ("void", "cancel"):
            reason = pick_key(b, ("reason", "note", "message"), None) if isinstance(b, dict) else None
            t = STORE.void_ticket(tid, reason)
            self.send_json({"ok": True, "action": "void", "ticket": t,
                            "gate": STORE.gate_detail(gid)})
            return
        winner = None
        round_raw = None
        if isinstance(b, dict):
            winner = pick_key(b, ("winner", "choice", "vote", "selected", "pick",
                                  "winner_label", "winner_side", "side", "result",
                                  "outcome"), None)
            round_raw = pick_key(b, ROUND_KEYS, None)
        if winner is None:
            winner = qget("winner") or qget("choice")
        if round_raw is None:
            round_raw = qget("round") or qget("round_id")
        t, record = STORE.reveal(tid, winner, round_raw)
        payload = STORE.gate_detail(gid)
        self.send_json({"ok": True, "action": "reveal", "ticket": t, "record": record,
                        "gate_id": gid, "gate": payload,
                        "evaluation": payload["evaluation"]}, 200)


ENDPOINT_LIST = [
    "GET /health", "GET /", "POST /api/models", "GET /api/models",
    "PUT /api/config {lambda}", "POST /api/config {lambda}", "GET /api/config",
    "POST /api/import {round,matches[]}", "POST /api/rounds/{round}/matches",
    "DELETE /api/rounds/{round}", "POST /api/withdraw {round}",
    "GET /api/estimate", "GET /api/pairs", "GET /api/pair?left=a&right=c",
    "POST /api/blind/orders {seed?}", "GET /api/blind/orders",
    "POST /api/blind/orders/{id}/reveal {winner,round}",
    "POST /api/blind/orders/{id}/void",
    "POST /api/blind/seat {seed,pair?}", "POST /api/reset",
    "POST /api/gates {baseline,candidates[],delta,tau,gate_id?}",
    "GET /api/gates", "GET /api/gates/{id}", "DELETE /api/gates/{id}",
    "GET /api/gates/{id}/status",
    "POST /api/gates/{id}/trials {round,matches[]}  (gate-only trials, w default 1)",
    "POST /api/gates/{id}/rounds/{round}/matches",
    "DELETE /api/gates/{id}/rounds/{round}",
    "POST /api/gates/{id}/withdraw {round}",
    "POST /api/gates/{id}/dispatch {seed?}  (max |L| pending -> blind ticket vs baseline)",
    "GET /api/gates/{id}/orders",
    "POST /api/gates/{id}/orders/{tid}/reveal {winner,round}  (global + gate)",
    "POST /api/gates/{id}/orders/{tid}/void",
]


def serve_port(port):
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, name=f"http-{port}", daemon=True)
    t.start()
    return httpd


def main():
    primary = int(os.environ.get("PORT", "8000"))
    extras = [int(x) for x in os.environ.get("EXTRA_PORTS", "8080,5000").split(",") if x.strip()]
    servers = [serve_port(primary)]
    for port in extras:
        if port == primary:
            continue
        try:
            servers.append(serve_port(port))
        except OSError as e:
            print(f"[warn] cannot bind extra port {port}: {e}", flush=True)
    print(f"GSB blind-match API listening on 0.0.0.0:{primary}"
          + (" plus " + ",".join(str(s.server_address[1]) for s in servers[1:]) if len(servers) > 1 else ""),
          flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    main()
