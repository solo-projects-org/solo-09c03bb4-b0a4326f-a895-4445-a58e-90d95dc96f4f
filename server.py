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
            return {"ok": True, "withdrawn_round": rid, "removed_cells": removed_cells,
                    "removed_game_units": removed_units, "remaining_rounds": len(self.rounds)}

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
            u, v = q["pair"]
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
                "std": q["std"],
                "score_diff_std": q["std"],
                "max_std": q["std"],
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
