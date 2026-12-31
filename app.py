import math
import random
import requests
import streamlit as st
from datetime import datetime, timedelta
from collections import Counter

st.set_page_config(page_title="Prédicteur score exact - API + IA", page_icon="⚽")

# ============================================================
# CONFIGURATION GÉNÉRALE
# ============================================================
GLOBAL_AVG = 1.35
ANALYSIS_DAYS = 365
TSDB_BASE = "https://www.thesportsdb.com/api/v1/json/3"

TEAM_NAME_MAP = {
    "thaïlande": "Thailand", "thailande": "Thailand",
    "france": "France", "allemagne": "Germany", "angleterre": "England",
    "espagne": "Spain", "italie": "Italy", "brésil": "Brazil", "bresil": "Brazil",
    "argentine": "Argentina", "pays-bas": "Netherlands", "belgique": "Belgium",
    "maroc": "Morocco", "cameroun": "Cameroon", "côte d'ivoire": "Ivory Coast",
    "senegal": "Senegal", "sénégal": "Senegal", "algérie": "Algeria",
    "algerie": "Algeria", "tunisie": "Tunisia", "egypte": "Egypt", "égypte": "Egypt",
    "portugal": "Portugal", "japon": "Japan", "corée du sud": "South Korea",
    "etats-unis": "United States", "états-unis": "United States",
    "mexique": "Mexico", "canada": "Canada", "australie": "Australia",
}

def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

RAPIDAPI_KEY = get_secret("RAPIDAPI_KEY", "")
HOST_SOFA = get_secret("RAPIDAPI_HOST_SOFA", "sofascore.p.rapidapi.com")
HOST_SPORTSBOOK = get_secret("RAPIDAPI_HOST_ODDS", "sportsbook-api2.p.rapidapi.com")
HOST_1XBET = get_secret("RAPIDAPI_HOST_1XBET", "1xbet-api.p.rapidapi.com")
HOST_BETMINER = get_secret("RAPIDAPI_HOST_BETMINER", "betminer.p.rapidapi.com")
HOST_GEMINI = get_secret("RAPIDAPI_HOST_GEMINI", "gemini-pro-ai.p.rapidapi.com")
HOST_GPT4O = get_secret("RAPIDAPI_HOST_GPT4O", "gpt-4o.p.rapidapi.com")
HOST_CLAUDE = get_secret("RAPIDAPI_HOST_CLAUDE", "claude-3-7-sonnet.p.rapidapi.com")

# ============================================================
# OUTILS MATHÉMATIQUES
# ============================================================
def poisson_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def poisson_random(lam):
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= random.random()
        if p <= L:
            return k - 1

def nb_pmf(k, mu, r=8.0):
    if mu <= 0:
        return 1.0 if k == 0 else 0.0
    p = mu / (mu + r)
    return (math.gamma(k + r) / (math.gamma(k + 1) * math.gamma(r))) * ((1 - p) ** r) * (p ** k)

def dc_tau(x, y, la, lb, rho=-0.04):
    if x == 0 and y == 0:
        return 1 - la * lb * rho
    if x == 0 and y == 1:
        return 1 + la * rho
    if x == 1 and y == 0:
        return 1 + lb * rho
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0

def trimmed_mean(values):
    if not values:
        return GLOBAL_AVG
    if len(values) >= 4:
        s = sorted(values)[1:-1]
        return sum(s) / len(s)
    return sum(values) / len(values)

def normalize_name(name):
    return TEAM_NAME_MAP.get(name.strip().lower(), name.strip())

def hash_team(name):
    return sum((i + 1) * ord(c) for i, c in enumerate(name)) % 10000

def _is_football_sport(sport):
    if not isinstance(sport, dict) or not sport:
        return None
    sid = sport.get("id")
    slug = str(sport.get("slug") or sport.get("name") or "").lower()
    if sid == 1:
        return True
    if "football" in slug or "soccer" in slug:
        return True
    if sid is not None or slug:
        return False
    return None

def _valid_football_score(hs, as_):
    if hs is None or as_ is None:
        return False
    try:
        hs = int(hs)
        as_ = int(as_)
    except Exception:
        return False
    if hs < 0 or as_ < 0:
        return False
    if hs > 12 or as_ > 12:
        return False
    return True

# ============================================================
# OUTILS JSON / PARSING
# ============================================================
def _as_list(data, keys):
    if data is None:
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in keys:
            v = data.get(k)
            if isinstance(v, list):
                return v
    return []

def _iter_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)
    else:
        yield str(obj)

def _to_number(v):
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace("%", "").replace(",", ".")
        try:
            return float(s)
        except Exception:
            return None
    return None

def _score_from(ev, side):
    candidates = [
        ev.get(side + "Score"),
        ev.get(side + "_score"),
        ev.get(side + "Goals"),
        ev.get(side + "_goals"),
    ]
    for c in candidates:
        if isinstance(c, dict):
            for k in ("current", "display", "normaltime", "value"):
                if c.get(k) is not None:
                    try:
                        return int(c[k])
                    except Exception:
                        pass
        elif c is not None:
            try:
                return int(c)
            except Exception:
                pass
    return None

def _team_name_from(ev, side):
    t = ev.get(side + "Team") or ev.get(side + "_team") or ev.get(side)
    if isinstance(t, dict):
        return t.get("name") or t.get("shortName") or t.get("strTeam") or ""
    return str(t) if t else ""

def _event_id(ev):
    return ev.get("id") or ev.get("eventId") or ev.get("event_id") or ev.get("idEvent")

def _event_date(ev):
    ts = ev.get("startTimestamp") or ev.get("startTime") or ev.get("timestamp")
    if ts is not None:
        try:
            return datetime.fromtimestamp(int(ts))
        except Exception:
            pass
    for key in ("strTimestamp", "date", "startDate", "start_time", "start"):
        v = ev.get(key)
        if isinstance(v, str) and v:
            try:
                return datetime.strptime(v[:19], "%Y-%m-%dT%H:%M:%S")
            except Exception:
                try:
                    return datetime.fromisoformat(v.replace("Z", "+00:00")).replace(tzinfo=None)
                except Exception:
                    pass
    return datetime.now()

def _event_to_match(ev, source):
    if not isinstance(ev, dict):
        return None
    home_name = _team_name_from(ev, "home")
    away_name = _team_name_from(ev, "away")
    hs = _score_from(ev, "home")
    as_ = _score_from(ev, "away")
    if not home_name or not away_name or not _valid_football_score(hs, as_):
        return None
    return {
        "date": _event_date(ev),
        "event_id": _event_id(ev),
        "home_name": home_name,
        "away_name": away_name,
        "home_score": int(hs),
        "away_score": int(as_),
        "stats_home": ev.get("stats_home"),
        "stats_away": ev.get("stats_away"),
        "real": True,
        "source": source,
    }

# ============================================================
# CLIENT RAPIDAPI GÉNÉRIQUE
# ============================================================
@st.cache_data(ttl=300)
def _rapidapi_get_cached(host, endpoint, params_items=()):
    key = get_secret("RAPIDAPI_KEY", "")
    if not key:
        return None, "Clé RAPIDAPI_KEY manquante"
    params = dict(params_items)
    url = f"https://{host}{endpoint}"
    headers = {
        "X-RapidAPI-Key": key,
        "X-RapidAPI-Host": host,
    }
    try:
        r = requests.get(url, headers=headers, params=params, timeout=15)
        if r.status_code == 200:
            return r.json(), None
        return None, f"HTTP {r.status_code} — {r.text[:200]}"
    except Exception as e:
        return None, str(e)

def rapidapi_get(host, endpoint, params=None):
    items = tuple(sorted((params or {}).items()))
    return _rapidapi_get_cached(host, endpoint, items)

def rapidapi_post(host, endpoint, payload):
    key = get_secret("RAPIDAPI_KEY", "")
    if not key:
        return None, "Clé RAPIDAPI_KEY manquante"
    url = f"https://{host}{endpoint}"
    headers = {
        "X-RapidAPI-Key": key,
        "X-RapidAPI-Host": host,
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        if r.status_code == 200:
            return r.json(), None
        return None, f"HTTP {r.status_code} — {r.text[:200]}"
    except Exception as e:
        return None, str(e)

# ============================================================
# THESPORTSDB
# ============================================================
@st.cache_data(ttl=600)
def _tsdb_get_cached(endpoint, params_items=()):
    params = dict(params_items)
    try:
        r = requests.get(f"{TSDB_BASE}{endpoint}", params=params, timeout=15)
        if r.status_code == 200:
            return r.json(), None
        return None, f"HTTP {r.status_code}"
    except Exception as e:
        return None, str(e)

def tsdb_get(endpoint, params=None):
    items = tuple(sorted((params or {}).items()))
    return _tsdb_get_cached(endpoint, items)

def tsdb_search_team(name):
    q = normalize_name(name)
    fallback = None
    for query in (name, q):
        data, err = tsdb_get("/searchteams.php", {"t": query})
        if data:
            teams = data.get("teams")
            if teams:
                for t in teams:
                    if isinstance(t, dict):
                        sport = str(t.get("strSport") or "").lower()
                        if "soccer" in sport or "football" in sport:
                            return t.get("idTeam"), t.get("strTeam", query), None
                        if fallback is None and t.get("idTeam"):
                            fallback = (t.get("idTeam"), t.get("strTeam", query), None)
    if fallback:
        return fallback
    return None, q, "Équipe non trouvée sur TheSportsDB"

def tsdb_team_last_matches(team_id):
    data, err = tsdb_get("/eventslast.php", {"id": team_id})
    if err or not data:
        return [], err
    results = data.get("results") or []
    cutoff = datetime.now() - timedelta(days=ANALYSIS_DAYS)
    out = []
    for ev in results:
        if isinstance(ev, dict):
            sport = str(ev.get("strSport") or "").lower()
            if sport and "soccer" not in sport and "football" not in sport:
                continue
        try:
            hs = int(ev.get("intHomeScore"))
            as_ = int(ev.get("intAwayScore"))
        except (TypeError, ValueError):
            continue
        if not _valid_football_score(hs, as_):
            continue
        dt = _event_date(ev)
        if dt < cutoff:
            continue
        out.append({
            "date": dt,
            "event_id": ev.get("idEvent"),
            "home_name": ev.get("strHomeTeam", ""),
            "away_name": ev.get("strAwayTeam", ""),
            "home_score": hs,
            "away_score": as_,
            "stats_home": None,
            "stats_away": None,
            "real": True,
            "source": "TheSportsDB",
        })
    return out, None

def tsdb_team_players(team_id):
    data, err = tsdb_get("/lookup_all_players.php", {"id": team_id})
    if err or not data:
        return []
    players = data.get("player") or []
    out = []
    for p in players:
        out.append({
            "name": p.get("strPlayer", "?"),
            "position": p.get("strPosition", ""),
        })
    return out

# ============================================================
# SOFASCORE VIA RAPIDAPI
# ============================================================
def sofa_search_team(name):
    q = normalize_name(name)
    fallback = None
    for query in (name, q):
        data, err = rapidapi_get(HOST_SOFA, "/search", {"q": query, "type": "teams"})
        if data:
            results = data.get("results") or data.get("teams") or []
            if isinstance(results, list):
                for item in results:
                    ent = item.get("entity") if isinstance(item, dict) and "entity" in item else item
                    if not isinstance(ent, dict) or not ent.get("id"):
                        continue
                    sport = ent.get("sport") or {}
                    is_fb = _is_football_sport(sport)
                    if is_fb is False:
                        continue
                    if is_fb is True:
                        return ent["id"], ent.get("name", query), None
                    if fallback is None:
                        fallback = (ent["id"], ent.get("name", query), None)
    if fallback:
        return fallback
    return None, q, "Équipe non trouvée sur Sofascore"

def _stat_key(name):
    n = name.lower()
    if "pass" in n and "accuracy" not in n and "%" not in n:
        return "passes"
    if "corner" in n:
        return "corners"
    if "shot" in n and "on target" in n:
        return "shots_on_target"
    if "shot" in n and ("off target" in n or "off-target" in n or "missed" in n):
        return "shots_off_target"
    if "yellow" in n:
        return "yellow_cards"
    if "foul" in n:
        return "fouls"
    return None

def _default_stats():
    return {
        "passes": 0.0,
        "corners": 0.0,
        "shots_on_target": 0.0,
        "shots_off_target": 0.0,
        "yellow_cards": 0.0,
        "fouls": 0.0,
    }

def _parse_stats_payload(data):
    if data is None:
        return None, None
    if isinstance(data, dict):
        groups = data.get("statistics") or data.get("stats") or data.get("data") or []
    elif isinstance(data, list):
        groups = data
    else:
        return None, None

    if isinstance(groups, dict):
        groups = [groups]

    home = _default_stats()
    away = _default_stats()
    found = False

    for group in groups:
        if not isinstance(group, dict):
            continue
        items = group.get("statisticsItems") or group.get("items") or []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("type") or ""
            key = _stat_key(name)
            if not key:
                continue
            hv = _to_number(item.get("home"))
            av = _to_number(item.get("away"))
            if hv is None:
                hv = _to_number(item.get("homeValue"))
            if av is None:
                av = _to_number(item.get("awayValue"))
            if hv is not None:
                home[key] = hv
                found = True
            if av is not None:
                away[key] = av
                found = True

    return (home, away) if found else (None, None)

def sofa_event_stats(event_id):
    candidates = [
        ("/matches/get-statistics", {"matchId": event_id}),
        ("/matches/get-statistics", {"eventId": event_id}),
        (f"/event/{event_id}/statistics", {}),
        (f"/matches/{event_id}/statistics", {}),
    ]
    for endpoint, params in candidates:
        data, err = rapidapi_get(HOST_SOFA, endpoint, params)
        if data:
            h, a = _parse_stats_payload(data)
            if h and a:
                return h, a
    return None, None

def team_matches_sofascore(team_id, with_stats=False, max_stats=3):
    candidates = [
        ("/teams/get-last-matches", {"teamId": team_id}),
        ("/teams/get-last-matches", {"teamId": team_id, "page": 0}),
        ("/teams/last-matches", {"teamId": team_id}),
        (f"/teams/events/last/0", {}),
    ]
    cutoff = datetime.now() - timedelta(days=ANALYSIS_DAYS)

    for endpoint, params in candidates:
        data, err = rapidapi_get(HOST_SOFA, endpoint, params)
        if not data:
            continue

        events = _as_list(data, ["events", "results", "matches", "data", "items"])
        matches = []
        seen = set()

        for ev in events:
            if isinstance(ev, dict):
                tournament = ev.get("tournament") or {}
                category = tournament.get("category") or {}
                sport = ev.get("sport") or category.get("sport") or {}
                if _is_football_sport(sport) is False:
                    continue

            m = _event_to_match(ev, "Sofascore/RapidAPI")
            if not m:
                continue
            if m["date"] < cutoff:
                continue
            eid = m.get("event_id")
            if eid and eid in seen:
                continue
            if eid:
                seen.add(eid)
            matches.append(m)

        if matches:
            if with_stats:
                count = 0
                for m in matches:
                    if count >= max_stats:
                        break
                    eid = m.get("event_id")
                    if not eid:
                        continue
                    sh, sa = sofa_event_stats(eid)
                    if sh and sa:
                        m["stats_home"] = sh
                        m["stats_away"] = sa
                        count += 1
            return matches

    return []

def team_players_sofascore(team_id):
    candidates = [
        ("/teams/get-players", {"teamId": team_id}),
        ("/teams/get-players", {"teamId": team_id, "page": 0}),
        ("/teams/players", {"teamId": team_id}),
        ("/teams/get-squad", {"teamId": team_id}),
    ]
    for endpoint, params in candidates:
        data, err = rapidapi_get(HOST_SOFA, endpoint, params)
        if not data:
            continue
        players = _as_list(data, ["players", "results", "squad", "data", "items"])
        out = []
        for p in players:
            if not isinstance(p, dict):
                continue
            base = p.get("player") if isinstance(p.get("player"), dict) else p
            name = base.get("name") or p.get("name") or p.get("strPlayer") or "?"
            pos = base.get("position") or p.get("position") or p.get("strPosition") or ""
            out.append({"name": name, "position": pos})
        if out:
            return out
    return []

# ============================================================
# COLLECTE UNIFIÉE DES ÉQUIPES
# ============================================================
def get_team_data(team_name, use_rapidapi=True, with_stats=False):
    out = {
        "matches": [],
        "source": "Aucune",
        "team_name": team_name,
        "sofa_id": None,
        "tsdb_id": None,
    }

    if use_rapidapi and RAPIDAPI_KEY:
        sid, sname, err = sofa_search_team(team_name)
        if sid:
            out["sofa_id"] = sid
            ms = team_matches_sofascore(sid, with_stats=with_stats)
            if ms:
                out["matches"] = ms
                out["source"] = "Sofascore/RapidAPI"
                out["team_name"] = sname
                return out

    tid, tname, err = tsdb_search_team(team_name)
    if tid:
        out["tsdb_id"] = tid
        ms, _ = tsdb_team_last_matches(tid)
        if ms:
            out["matches"] = ms
            out["source"] = "TheSportsDB"
            out["team_name"] = tname
            return out

    return out

def get_team_players(team_name, sofa_id, tsdb_id, use_rapidapi=True):
    players = []
    if use_rapidapi and sofa_id:
        players = team_players_sofascore(sofa_id)
    if not players and tsdb_id:
        players = tsdb_team_players(tsdb_id)
    return players

# ============================================================
# SIMULATION 1 AN ASYMÉTRIQUE PAR ÉQUIPE
# ============================================================
def simulate_team_year(team_name):
    seed = hash_team(team_name)
    rng = random.Random(seed)
    att = 0.85 + (rng.random() * 0.5)
    deff = 0.85 + (rng.random() * 0.4)
    out = []
    base = datetime.now() - timedelta(days=ANALYSIS_DAYS)
    num = 12
    for i in range(num):
        is_home = (i % 2 == 0)
        lam_t = max(0.45, min(2.1, GLOBAL_AVG * att * (1.08 if is_home else 1.0) * rng.gauss(1.0, 0.08)))
        lam_o = max(0.45, min(2.1, GLOBAL_AVG * deff * (0.92 if is_home else 1.0) * rng.gauss(1.0, 0.08)))
        tg = poisson_random(lam_t)
        og = poisson_random(lam_o)
        opp = f"Adversaire_{rng.randint(1, 6)}"
        home = team_name if is_home else opp
        away = opp if is_home else team_name
        hs, as_ = (tg, og) if is_home else (og, tg)
        out.append({
            "date": base + timedelta(days=i * (ANALYSIS_DAYS // num)),
            "event_id": None,
            "home_name": home,
            "away_name": away,
            "home_score": hs,
            "away_score": as_,
            "stats_home": None,
            "stats_away": None,
            "real": False,
            "source": "Simulation",
        })
    return out

# ============================================================
# FEATURES ADAPTATIVES
# ============================================================
def estimate_sample_baseline(matches):
    goals_per_team = []
    for m in matches:
        hs = m.get("home_score")
        as_ = m.get("away_score")
        if not _valid_football_score(hs, as_):
            continue
        goals_per_team.append(int(hs))
        goals_per_team.append(int(as_))

    if len(goals_per_team) < 6:
        return GLOBAL_AVG, 0.0

    s = sorted(goals_per_team)
    cut = max(1, int(len(s) * 0.05))
    trimmed = s[cut:-cut] if len(s) > 2 * cut else s
    avg = sum(trimmed) / len(trimmed)

    if avg > 3.0:
        return GLOBAL_AVG, 0.0

    var = sum((x - avg) ** 2 for x in trimmed) / len(trimmed)
    std = math.sqrt(var)
    avg = max(0.7, min(2.8, avg))
    return avg, std

def estimate_strength(team_matches, team_name, baseline_avg=None):
    gf, ga = [], []
    for m in team_matches:
        if m["home_name"] == team_name:
            gf.append(m["home_score"])
            ga.append(m["away_score"])
        elif m["away_name"] == team_name:
            gf.append(m["away_score"])
            ga.append(m["home_score"])

    base = baseline_avg if baseline_avg else GLOBAL_AVG

    if not gf:
        h = hash_team(team_name)
        return 0.9 + (h % 30) / 100.0, 0.9 + ((h // 30) % 30) / 100.0

    avg_gf = trimmed_mean(gf)
    avg_ga = trimmed_mean(ga)

    att = max(0.35, min(2.40, avg_gf / base))
    dff = max(0.35, min(2.40, avg_ga / base))
    return att, dff

def compute_momentum(team_matches, team_name, decay=0.85):
    ms = [m for m in team_matches if m["home_name"] == team_name or m["away_name"] == team_name]
    ms.sort(key=lambda x: x["date"], reverse=True)
    if not ms:
        return 1.0
    ws = wsum = 0.0
    for i, m in enumerate(ms[:8]):
        gd = (m["home_score"] - m["away_score"]) if m["home_name"] == team_name else (m["away_score"] - m["home_score"])
        w = decay ** i
        ws += gd * w
        wsum += w
    if wsum == 0:
        return 1.0
    return max(0.88, min(1.12, 1.0 + (ws / wsum) * 0.04))

def get_repeated_scores(team_matches, team_name):
    scores = []
    for m in team_matches:
        hs = m.get("home_score")
        as_ = m.get("away_score")
        if not _valid_football_score(hs, as_):
            continue
        if m["home_name"] == team_name:
            scores.append((int(hs), int(as_)))
        elif m["away_name"] == team_name:
            scores.append((int(as_), int(hs)))
    return Counter(scores).most_common(5)

def squad_factor(players, team_name):
    if not players:
        h = hash_team(team_name)
        return 0.96 + (h % 15) / 200.0, []
    total = 0.0
    top = []
    for p in players[:25]:
        name = p.get("name") or p.get("strPlayer") or "?"
        pos = (p.get("position") or p.get("strPosition") or "").lower()
        if "forward" in pos or "striker" in pos or "attaquant" in pos:
            total += 1.0
        elif "midfield" in pos or "milieu" in pos:
            total += 0.6
        elif "goalkeeper" in pos or "gardien" in pos:
            total -= 0.3
        if len(top) < 5:
            top.append({"name": name, "position": pos or "?"})
    factor = 1.0 + max(-0.05, min(0.08, total / 60.0))
    return factor, top

def estimate_stats(team_matches, team_name):
    h = hash_team(team_name)
    rng = random.Random(h)
    att, _ = estimate_strength(team_matches, team_name)
    return {
        "passes": round(380 + att * 120 + rng.randint(-25, 25), 1),
        "corners": round(4.0 + att * 2.0 + rng.uniform(-0.6, 0.6), 1),
        "shots_on_target": round(3.0 + att * 2.2 + rng.uniform(-0.4, 0.4), 1),
        "shots_off_target": round(6.0 + att * 2.5 + rng.uniform(-0.8, 0.8), 1),
        "yellow_cards": round(1.8 + rng.uniform(-0.5, 0.7), 1),
        "fouls": round(13.0 + rng.uniform(-2, 3), 1),
    }

def aggregate_stats_from_matches(matches, team_name):
    stats_list = []
    for m in matches:
        if m.get("home_name") == team_name and m.get("stats_home"):
            stats_list.append(m["stats_home"])
        elif m.get("away_name") == team_name and m.get("stats_away"):
            stats_list.append(m["stats_away"])
    if not stats_list:
        return None
    keys = ["passes", "corners", "shots_on_target", "shots_off_target", "yellow_cards", "fouls"]
    n = len(stats_list)
    return {k: sum(s.get(k, 0) for s in stats_list) / n for k in keys}

# ============================================================
# COTES BOOKMAKERS
# ============================================================
def _new_odds():
    return {"home": None, "draw": None, "away": None, "over25": None, "under25": None}

def _odds_complete(odds):
    return bool(odds.get("home") and odds.get("draw") and odds.get("away"))

def _outcome_name(o):
    if isinstance(o, str):
        return o
    if not isinstance(o, dict):
        return ""
    return str(
        o.get("name")
        or o.get("label")
        or o.get("outcome")
        or o.get("selection")
        or o.get("title")
        or ""
    )

def _price_from_outcome(o):
    if not isinstance(o, dict):
        return None
    for k in ("price", "odds", "decimal", "value", "bestOdds", "priceDecimal"):
        v = _to_number(o.get(k))
        if v is not None and v > 1:
            return v
    prob = _to_number(o.get("probability") or o.get("prob"))
    if prob is not None and prob > 0:
        if prob > 1:
            prob = prob / 100.0
        if 0 < prob < 1:
            return 1.0 / prob
    return None

def _assign_outcome(name, price, odds, team_a, team_b):
    if not name or not price:
        return
    n = name.lower().strip()
    ta = team_a.lower()
    tb = team_b.lower()

    if odds.get("draw") is None and (n in ("x", "draw", "nul", "tie") or "draw" in n or "nul" in n):
        odds["draw"] = price
    elif odds.get("over25") is None and "over" in n and ("2.5" in n or "2,5" in n or "2_5" in n):
        odds["over25"] = price
    elif odds.get("under25") is None and "under" in n and ("2.5" in n or "2,5" in n or "2_5" in n):
        odds["under25"] = price
    elif odds.get("home") is None and (ta in n or n in ("1", "home", "team1", "home team")):
        odds["home"] = price
    elif odds.get("away") is None and (tb in n or n in ("2", "away", "team2", "away team")):
        odds["away"] = price

def _scan_odds_json(obj, team_a, team_b, odds, depth=0):
    if obj is None or depth > 8:
        return
    if isinstance(obj, dict):
        for k in ("home", "draw", "away"):
            if odds.get(k) is None and k in obj:
                p = _to_number(obj.get(k))
                if p and p > 1:
                    odds[k] = p
        outcomes = obj.get("outcomes") or obj.get("prices") or obj.get("selections") or obj.get("results")
        if isinstance(outcomes, list):
            for o in outcomes:
                if isinstance(o, dict):
                    name = _outcome_name(o)
                    price = _price_from_outcome(o)
                    _assign_outcome(name, price, odds, team_a, team_b)
        for v in obj.values():
            _scan_odds_json(v, team_a, team_b, odds, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _scan_odds_json(item, team_a, team_b, odds, depth + 1)

def _odds_result_dict(odds, source):
    return {
        "home": odds.get("home"),
        "draw": odds.get("draw"),
        "away": odds.get("away"),
        "over25": odds.get("over25"),
        "under25": odds.get("under25"),
        "source": source,
    }

def calibrate_from_odds(oh, od, oa, over=None, under=None):
    if oh <= 1 or od <= 1 or oa <= 1:
        return None
    ph, pd, pa = 1 / oh, 1 / od, 1 / oa
    tot = ph + pd + pa
    ph, pd, pa = ph / tot, pd / tot, pa / tot

    p_over = None
    if over and under and over > 1 and under > 1:
        po, pu = 1 / over, 1 / under
        p_over = po / (po + pu)

    best = None
    vals = [0.3 + 0.1 * i for i in range(30)]
    for la in vals:
        for lb in vals:
            a_win = draw = b_win = 0.0
            for i in range(6):
                for j in range(6):
                    p = poisson_pmf(i, la) * poisson_pmf(j, lb)
                    if i > j:
                        a_win += p
                    elif i == j:
                        draw += p
                    else:
                        b_win += p
            s = a_win + draw + b_win
            if s <= 0:
                continue
            a_win, draw, b_win = a_win / s, draw / s, b_win / s
            err = (a_win - ph) ** 2 + (draw - pd) ** 2 + (b_win - pa) ** 2
            if p_over is not None:
                pov = sum(
                    poisson_pmf(i, la) * poisson_pmf(j, lb)
                    for i in range(6)
                    for j in range(6)
                    if i + j > 2
                ) / s
                err += (pov - p_over) ** 2
            if best is None or err < best[0]:
                best = (err, la, lb)
    return (best[1], best[2]) if best else None

def _find_event_by_teams(events_json, team_a, team_b):
    items = _as_list(events_json, ["events", "results", "matches", "data", "items"])
    if not items and isinstance(events_json, dict):
        items = [events_json]
    ta = [team_a.lower(), normalize_name(team_a).lower()]
    tb = [team_b.lower(), normalize_name(team_b).lower()]
    for ev in items:
        txt = " ".join(_iter_strings(ev)).lower()
        if any(x in txt for x in ta) and any(x in txt for x in tb):
            return ev
    return None

def _collect_market_keys(obj):
    keys = []

    def rec(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("marketKey", "market_key", "marketId") and isinstance(v, (str, int)):
                    s = str(v)
                    if s not in keys:
                        keys.append(s)
                elif k == "key" and isinstance(v, (str, int)) and "market" in str(x).lower():
                    s = str(v)
                    if s not in keys:
                        keys.append(s)
                rec(v)
        elif isinstance(x, list):
            for i in x:
                rec(i)

    rec(obj)
    return keys[:5]

# ============================================================
# SPORTSBOOK API
# ============================================================
def sportsbook_events():
    last_err = None
    for endpoint, params in [
        ("/v0/events/", {}),
        ("/v0/events", {}),
        ("/v0/events/", {"sport": "football"}),
    ]:
        data, err = rapidapi_get(HOST_SPORTSBOOK, endpoint, params)
        if data:
            return data, None
        last_err = err
    return None, last_err

def sportsbook_competitions():
    return rapidapi_get(HOST_SPORTSBOOK, "/v0/competitions/")

def sportsbook_competition_events(comp_key):
    return rapidapi_get(HOST_SPORTSBOOK, f"/v0/competitions/{comp_key}/events")

def sportsbook_event(event_key):
    return rapidapi_get(HOST_SPORTSBOOK, f"/v0/events/{event_key}")

def sportsbook_event_markets(event_key):
    for endpoint in [
        f"/v0/events/{event_key}/markets",
        f"/v1/events/{event_key}/markets",
        f"/v0/events/{event_key}/markets/",
    ]:
        data, err = rapidapi_get(HOST_SPORTSBOOK, endpoint)
        if data:
            return data, None
    return None, "Endpoint marchés Sportsbook introuvable"

def sportsbook_market_outcomes(market_key):
    for kind in ("closing", "latest"):
        for base in ("/v1/markets/{}/outcomes/{}", "/v0/markets/{}/outcomes/{}"):
            endpoint = base.format(market_key, kind)
            data, err = rapidapi_get(HOST_SPORTSBOOK, endpoint)
            if data:
                return data, None
    return None, None

def fetch_odds_sportsbook(team_a, team_b):
    if not RAPIDAPI_KEY:
        return None, "Clé RapidAPI manquante"

    events, err = sportsbook_events()
    ev = _find_event_by_teams(events, team_a, team_b) if events else None

    if not ev:
        comps, err2 = sportsbook_competitions()
        comp_list = _as_list(comps, ["competitions", "results", "data", "items"])
        for c in comp_list[:12]:
            if not isinstance(c, dict):
                continue
            ckey = c.get("competitionKey") or c.get("key") or c.get("id")
            if not ckey:
                continue
            evs, _ = sportsbook_competition_events(ckey)
            ev = _find_event_by_teams(evs, team_a, team_b) if evs else None
            if ev:
                break

    if not ev:
        return None, "Match introuvable sur Sportsbook API"

    event_key = ev.get("eventKey") or ev.get("key") or ev.get("id")
    if not event_key:
        return None, "eventKey Sportsbook introuvable"

    odds = _new_odds()
    _scan_odds_json(ev, team_a, team_b, odds)

    detail, _ = sportsbook_event(event_key)
    if detail:
        _scan_odds_json(detail, team_a, team_b, odds)

    markets, _ = sportsbook_event_markets(event_key)
    if markets:
        _scan_odds_json(markets, team_a, team_b, odds)
        for mk in _collect_market_keys(markets)[:3]:
            data, _ = sportsbook_market_outcomes(mk)
            if data:
                _scan_odds_json(data, team_a, team_b, odds)

    if _odds_complete(odds):
        return _odds_result_dict(odds, "Sportsbook API"), None
    return None, "Cotes 1X2 incomplètes sur Sportsbook API"

# ============================================================
# 1XBET API
# ============================================================
def fetch_odds_1xbet(team_a, team_b):
    if not RAPIDAPI_KEY:
        return None, "Clé RapidAPI manquante"

    ev = None
    for endpoint, params in [
        ("/sports/1/matches", {"mode": "line", "lng": "en"}),
        ("/matches", {"sportId": 1, "mode": "line", "lng": "en"}),
    ]:
        data, err = rapidapi_get(HOST_1XBET, endpoint, params)
        ev = _find_event_by_teams(data, team_a, team_b) if data else None
        if ev:
            break

    if not ev:
        leagues_data, _ = rapidapi_get(HOST_1XBET, "/sports/1/leagues", {"mode": "line"})
        leagues = _as_list(leagues_data, ["leagues", "results", "data", "items"])
        for lg in leagues[:12]:
            if not isinstance(lg, dict):
                continue
            lid = lg.get("id") or lg.get("leagueId") or lg.get("key")
            if not lid:
                continue
            for endpoint in (f"/leagues/{lid}/matches", f"/sports/1/leagues/{lid}/matches"):
                mdata, _ = rapidapi_get(HOST_1XBET, endpoint, {"mode": "line", "lng": "en"})
                ev = _find_event_by_teams(mdata, team_a, team_b) if mdata else None
                if ev:
                    break
            if ev:
                break

    if not ev:
        return None, "Match introuvable sur 1xBet API"

    odds = _new_odds()
    _scan_odds_json(ev, team_a, team_b, odds)

    mid = ev.get("id") or ev.get("matchId") or ev.get("key")
    if mid:
        for endpoint in (f"/matches/{mid}/markets", f"/match/{mid}/markets"):
            mdata, _ = rapidapi_get(HOST_1XBET, endpoint, {"mode": "line", "lng": "en"})
            if mdata:
                _scan_odds_json(mdata, team_a, team_b, odds)
                break

if _odds_complete(odds):
        return _odds_result_dict(odds, "1xBet API"), None
    return None, "Cotes 1X2 incomplètes sur 1xBet API"

# ============================================================
# BETMINER
# ============================================================
def fetch_odds_betminer(team_a, team_b):
    if not RAPIDAPI_KEY:
        return None, "Clé RapidAPI manquante"

    date_str = datetime.now().strftime("%Y-%m-%d")
    ev = None
    for d in (date_str, (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")):
        data, _ = rapidapi_get(HOST_BETMINER, "/bm/v4/football/events", {"date": d})
        ev = _find_event_by_teams(data, team_a, team_b) if data else None
        if ev:
            break

    if not ev:
        return None, "Match introuvable sur BetMiner"

    odds = _new_odds()
    _scan_odds_json(ev, team_a, team_b, odds)

    eid = ev.get("id") or ev.get("eventId") or ev.get("event_id")
    if eid:
        for endpoint in (
            f"/bm/v4/football/events/{eid}/probabilities",
            f"/bm/v4/football/events/{eid}/odds",
        ):
            data, _ = rapidapi_get(HOST_BETMINER, endpoint)
            if data:
                _scan_odds_json(data, team_a, team_b, odds)
                break

    if _odds_complete(odds):
        return _odds_result_dict(odds, "BetMiner"), None
    return None, "Cotes 1X2 incomplètes sur BetMiner"

# ============================================================
# RÉCUPÉRATION AUTOMATIQUE DES COTES
# ============================================================
def fetch_auto_odds(team_a, team_b):
    errors = []
    providers = [
        ("Sportsbook", fetch_odds_sportsbook),
        ("1xBet", fetch_odds_1xbet),
        ("BetMiner", fetch_odds_betminer),
    ]
    for name, func in providers:
        try:
            odds, err = func(team_a, team_b)
            if odds and _odds_complete(odds):
                return odds, None
            if err:
                errors.append(f"{name}: {err}")
        except Exception as e:
            errors.append(f"{name}: {e}")
    return None, " | ".join(errors) if errors else "Aucune API de cotes n'a renvoyé de 1X2 complet"

# ============================================================
# MODÈLES DE PRÉDICTION
# ============================================================
def matrix_from_pmf(pmf_a, pmf_b, max_goals=8, tau_func=None):
    mat = []
    for i in range(max_goals + 1):
        row = []
        for j in range(max_goals + 1):
            p = pmf_a(i) * pmf_b(j)
            if tau_func:
                p *= tau_func(i, j)
            row.append(p)
        mat.append(row)
    tot = sum(sum(r) for r in mat)
    return [[p / tot for p in r] for r in mat] if tot > 0 else mat

def model_dixon_coles(la, lb):
    return matrix_from_pmf(
        lambda k: poisson_pmf(k, la),
        lambda k: poisson_pmf(k, lb),
        tau_func=lambda i, j: dc_tau(i, j, la, lb),
    )

def model_negative_binomial(la, lb):
    return matrix_from_pmf(
        lambda k: nb_pmf(k, la, r=8.0),
        lambda k: nb_pmf(k, lb, r=8.0),
    )

def model_time_weighted(team_a_matches, team_b_matches, name_a, name_b,
                        baseline_avg=None, decay=0.85):
    base = baseline_avg if baseline_avg else GLOBAL_AVG

    def weighted_lambda(ms, name):
        ms = [m for m in ms if m["home_name"] == name or m["away_name"] == name]
        ms.sort(key=lambda x: x["date"], reverse=True)
        if not ms:
            return base
        num = den = 0.0
        for i, m in enumerate(ms[:10]):
            g = m["home_score"] if m["home_name"] == name else m["away_score"]
            w = decay ** i
            num += g * w
            den += w
        val = num / den if den else base
        return max(base * 0.3, min(base * 2.2, val))

    la = weighted_lambda(team_a_matches, name_a)
    lb = weighted_lambda(team_b_matches, name_b)
    return matrix_from_pmf(lambda k: poisson_pmf(k, la),
                           lambda k: poisson_pmf(k, lb)), la, lb

def model_monte_carlo(la, lb, n=10000, max_goals=8):
    mat = [[0] * (max_goals + 1) for _ in range(max_goals + 1)]
    for _ in range(n):
        i = min(max_goals, poisson_random(la))
        j = min(max_goals, poisson_random(lb))
        mat[i][j] += 1
    tot = sum(sum(r) for r in mat)
    return [[p / tot for p in r] for r in mat] if tot > 0 else mat

def model_ensemble(matrices, repeated_scores=None):
    n = len(matrices)
    max_g = len(matrices[0]) - 1
    if n == 4:
        weights = [0.40, 0.20, 0.20, 0.20]
    else:
        weights = [1.0 / n] * n
    mat = [[0.0] * (max_g + 1) for _ in range(max_g + 1)]
    for w, m in zip(weights, matrices):
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                mat[i][j] += w * m[i][j]
    if repeated_scores:
        total_rep = sum(c for _, c in repeated_scores)
        if total_rep > 0:
            for (i, j), c in repeated_scores:
                if i <= max_g and j <= max_g:
                    mat[i][j] = 0.95 * mat[i][j] + 0.05 * (c / total_rep)
    tot = sum(sum(r) for r in mat)
    return [[p / tot for p in r] for r in mat] if tot > 0 else mat

# ============================================================
# IA : GEMINI / GPT-4O / CLAUDE
# ============================================================
def _extract_ai_text(data):
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        if "choices" in data:
            try:
                return data["choices"][0]["message"]["content"]
            except Exception:
                pass
        if "candidates" in data:
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                pass
        for key in ("text", "content", "response", "message", "output", "result"):
            v = data.get(key)
            if isinstance(v, str) and v.strip():
                return v
            if isinstance(v, dict):
                t = _extract_ai_text(v)
                if t:
                    return t
    if isinstance(data, list):
        for item in data:
            t = _extract_ai_text(item)
            if t:
                return t
    return None

def _ai_post(host, endpoint, payload):
    data, err = rapidapi_post(host, endpoint, payload)
    if err or not data:
        return None, err
    text = _extract_ai_text(data)
    if text:
        return text, None
    return None, f"Réponse IA vide: {str(data)[:200]}"

def ai_call_gemini(prompt):
    payloads = [
        ("/", {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}),
        ("/api/v1/generate", {"prompt": prompt}),
    ]
    last_err = None
    for endpoint, payload in payloads:
        text, err = _ai_post(HOST_GEMINI, endpoint, payload)
        if text:
            return text, None
        last_err = err
    return None, last_err

def ai_call_gpt4o(prompt):
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Tu es un analyste sportif expert."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 600,
    }
    last_err = None
    for endpoint in ("/chat/completions", "/"):
        text, err = _ai_post(HOST_GPT4O, endpoint, payload)
        if text:
            return text, None
        last_err = err
    return None, last_err

def ai_call_claude(prompt):
    payload = {
        "model": "claude-3-7-sonnet",
        "max_tokens": 600,
        "messages": [
            {"role": "user", "content": prompt},
        ],
    }
    last_err = None
    for endpoint in ("/", "/chat/completions"):
        text, err = _ai_post(HOST_CLAUDE, endpoint, payload)
        if text:
            return text, None
        last_err = err
    return None, last_err

def ai_ask(prompt, provider="auto"):
    providers = {
        "Gemini": ai_call_gemini,
        "GPT-4o": ai_call_gpt4o,
        "Claude 3.7 Sonnet": ai_call_claude,
    }
    if provider in providers:
        order = [provider]
    else:
        order = ["Gemini", "GPT-4o", "Claude 3.7 Sonnet"]

    errors = []
    for name in order:
        try:
            text, err = providers[name](prompt)
            if text:
                return text, name
            errors.append(f"{name}: {err}")
        except Exception as e:
            errors.append(f"{name}: {e}")
    return None, " | ".join(errors)

def build_ai_prompt(s):
    lines = [
        "Tu es un analyste sportif. Analyse ce match de football sans inventer de données.",
        f"Match : {s['team_a']} (domicile) vs {s['team_b']} (extérieur).",
        f"Matchs analysés : {s['team_a']}={s['n_matches'][0]}, {s['team_b']}={s['n_matches'][1]}.",
        f"Espérances de buts : {s['team_a']}={s['lambdas'][0]:.2f}, {s['team_b']}={s['lambdas'][1]:.2f}.",
        f"Momentum : {s['team_a']}={s['momentum'][0]:.3f}, {s['team_b']}={s['momentum'][1]:.3f}.",
        f"Source des λ : {s['source_lambda']}.",
        f"Source des cotes : {s['odds_source']}.",
    ]
    if s.get("odds"):
        o = s["odds"]
        lines.append(
            f"Cotes : 1={o.get('home')}, X={o.get('draw')}, 2={o.get('away')}, "
            f"Over2.5={o.get('over25')}, Under2.5={o.get('under25')}."
        )
    lines.append("Scores exacts les plus probables :")
    for (i, j), p in s["top_scores"][:8]:
        lines.append(f"  {i}-{j} : {p:.2f}%")
    o = s["outcomes"]
    lines.append(
        f"1X2 : victoire {s['team_a']} {o['A']:.2f}%, nul {o['N']:.2f}%, "
        f"victoire {s['team_b']} {o['B']:.2f}%."
    )
    lines.append("Rédige une analyse courte, cohérente et prudente.")
    return "\n".join(lines)

# ============================================================
# PIPELINE PRÉDICTION
# ============================================================
def run_prediction(
    team_a,
    team_b,
    weather,
    enable_api,
    enable_auto_odds,
    enable_detailed_stats,
    odds_1,
    odds_X,
    odds_2,
    odds_over,
    odds_under,
):
    data_a = get_team_data(team_a, use_rapidapi=enable_api, with_stats=enable_detailed_stats)
    data_b = get_team_data(team_b, use_rapidapi=enable_api, with_stats=enable_detailed_stats)

    matches_a = data_a["matches"]
    matches_b = data_b["matches"]
    name_a = data_a.get("team_name") or team_a
    name_b = data_b.get("team_name") or team_b

    real_a = bool(matches_a)
    real_b = bool(matches_b)

    if not matches_a:
        matches_a = simulate_team_year(team_a)
        name_a = team_a
    if not matches_b:
        matches_b = simulate_team_year(team_b)
        name_b = team_b

    real_dataset = []
    if real_a:
        real_dataset.extend(matches_a)
    if real_b:
        real_dataset.extend(matches_b)
    if not real_dataset:
        real_dataset = matches_a + matches_b

    sample_avg, sample_std = estimate_sample_baseline(real_dataset)
    base_avg = sample_avg

    att_a, def_a = estimate_strength(matches_a, name_a, baseline_avg=base_avg)
    att_b, def_b = estimate_strength(matches_b, name_b, baseline_avg=base_avg)

    mom_a = compute_momentum(matches_a, name_a)
    mom_b = compute_momentum(matches_b, name_b)

    players_a = get_team_players(team_a, data_a.get("sofa_id"), data_a.get("tsdb_id"), enable_api)
    players_b = get_team_players(team_b, data_b.get("sofa_id"), data_b.get("tsdb_id"), enable_api)

    sq_a, top_a = squad_factor(players_a, name_a)
    sq_b, top_b = squad_factor(players_b, name_b)

    repeated_a = get_repeated_scores(matches_a, name_a)
    repeated_b = get_repeated_scores(matches_b, name_b)

    auto_odds = None
    auto_error = None
    manual_odds = (odds_1 > 1 and odds_X > 1 and odds_2 > 1)

    if manual_odds:
        use_1, use_X, use_2 = odds_1, odds_X, odds_2
        use_over = odds_over if odds_over > 1 else None
        use_under = odds_under if odds_under > 1 else None
        odds_source_label = "Cotes manuelles"
    elif enable_auto_odds and enable_api:
        auto_odds, auto_error = fetch_auto_odds(team_a, team_b)
        if auto_odds:
            use_1, use_X, use_2 = auto_odds["home"], auto_odds["draw"], auto_odds["away"]
            use_over = auto_odds.get("over25")
            use_under = auto_odds.get("under25")
            odds_source_label = auto_odds.get("source", "API cotes")
        else:
            use_1 = use_X = use_2 = 0
            use_over = use_under = None
            odds_source_label = "Aucune cote"
    else:
        use_1 = use_X = use_2 = 0
        use_over = use_under = None
        odds_source_label = "Aucune cote"

    odds_cal = calibrate_from_odds(use_1, use_X, use_2, use_over, use_under)

    if odds_cal:
        lam_a, lam_b = odds_cal
        source_lambda = f"Côtes ({odds_source_label})"
    else:
        lam_a = base_avg * att_a * def_b * 1.05 * mom_a * sq_a
        lam_b = base_avg * att_b * def_a * mom_b * sq_b

        low_cap = max(0.25, base_avg * 0.25)
        high_cap = max(3.5, min(6.0, base_avg * 2.6 + sample_std * 0.6))
        lam_a = max(low_cap, min(high_cap, lam_a))
        lam_b = max(low_cap, min(high_cap, lam_b))
        source_lambda = (
            f"Modèle adaptatif (moyenne apprise={base_avg:.2f} buts/équipe, "
            f"écart-type={sample_std:.2f})"
        )

    wf = {"clear": 1.0, "rain": 0.93, "windy": 0.95, "cold": 0.97, "hot": 0.96}.get(weather, 1.0)
    lam_a *= wf
    lam_b *= wf

m_dc = model_dixon_coles(lam_a, lam_b)
    m_nb = model_negative_binomial(lam_a, lam_b)
    m_tw, _, _ = model_time_weighted(
        matches_a, matches_b, name_a, name_b, baseline_avg=base_avg
    )
    m_mc = model_monte_carlo(lam_a, lam_b)
    m_ens = model_ensemble([m_dc, m_nb, m_tw, m_mc], repeated_a)

    models = {
        "Dixon-Coles": m_dc,
        "Negative Binomial": m_nb,
        "Poisson pondéré (1 an)": m_tw,
        "Monte Carlo (10k)": m_mc,
        "Ensemble bayésien": m_ens,
    }

    source_matchs = f"{team_a}: {data_a['source'] if real_a else 'Simulation'} | {team_b}: {data_b['source'] if real_b else 'Simulation'}"
    st.success(f"Matchs analysés sur 1 an — {source_matchs} — Cotes : {odds_source_label}")

    if auto_error and not manual_odds:
        st.info(f"Cotes automatiques indisponibles : {auto_error}")

    st.subheader(f"📊 {team_a} vs {team_b}")
    st.write(f"- Momentum : {team_a} **{mom_a:.3f}** | {team_b} **{mom_b:.3f}**")
    st.write(f"- Attaque/Défense : {team_a} **{att_a:.2f}/{def_a:.2f}** | {team_b} **{att_b:.2f}/{def_b:.2f}**")
    st.write(f"- Impact météo ({weather}) : **{wf:.3f}**")
    st.write(f"- Espérance de buts (λ) : **{team_a} {lam_a:.2f}** | **{team_b} {lam_b:.2f}**")
    st.write(f"- Source des λ : **{source_lambda}**")
    st.write(
        f"- Profil de l'échantillon analysé : **{base_avg:.2f} buts par équipe/match** "
        f"(écart-type {sample_std:.2f})"
    )
    if odds_source_label != "Aucune cote":
        st.write(f"- Cotes utilisées : 1={use_1:.2f}, X={use_X:.2f}, 2={use_2:.2f}")

    sa = aggregate_stats_from_matches(matches_a, name_a) or estimate_stats(matches_a, name_a)
    sb = aggregate_stats_from_matches(matches_b, name_b) or estimate_stats(matches_b, name_b)

    st.markdown("**Statistiques moyennes estimées (1 an)**")
    st.table({
        team_a: {k: round(v, 1) for k, v in sa.items()},
        team_b: {k: round(v, 1) for k, v in sb.items()},
    })

    st.markdown("**Joueurs clés (si disponibles via API)**")
    for label, top in [(team_a, top_a), (team_b, top_b)]:
        st.write(f"*{label}* :")
        if top:
            for p in top:
                st.write(f"  - {p['name']} ({p['position']})")
        else:
            st.write("  - Données joueurs non disponibles")

    st.markdown("**Scores les plus répétitifs (1 an)**")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"*{team_a}*")
        for (i, j), c in repeated_a:
            st.write(f"- {i}-{j} : {c} fois")
    with c2:
        st.write(f"*{team_b}*")
        for (i, j), c in repeated_b:
            st.write(f"- {i}-{j} : {c} fois")

    st.subheader("🎯 Scores exacts par modèle")
    for mname, matrix in models.items():
        scores = []
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                p = matrix[i][j] * 100
                if p > 0.08:
                    scores.append(((i, j), p))
        scores.sort(key=lambda x: x[1], reverse=True)
        with st.expander(mname, expanded=(mname == "Ensemble bayésien")):
            for (i, j), p in scores[:8]:
                st.write(f"- **{i}-{j}** : {p:.2f}%")
            if scores:
                (bi, bj), bp = scores[0]
                st.success(f"Top : {team_a} {bi}-{bj} {team_b} ({bp:.2f}%)")

    scores_ens = []
    for i in range(len(m_ens)):
        for j in range(len(m_ens[i])):
            p = m_ens[i][j] * 100
            if p > 0.08:
                scores_ens.append(((i, j), p))
    scores_ens.sort(key=lambda x: x[1], reverse=True)

    if scores_ens:
        (bi, bj), bp = scores_ens[0]
        st.success(f"⭐ Score le plus probable (consensus) : {team_a} {bi}-{bj} {team_b} ({bp:.2f}%)")

    a_win = sum(m_ens[i][j] for i in range(len(m_ens)) for j in range(len(m_ens)) if i > j) * 100
    draw = sum(m_ens[i][i] for i in range(len(m_ens))) * 100
    b_win = 100 - a_win - draw

    over25_prob = sum(
        m_ens[i][j] * 100
        for i in range(len(m_ens))
        for j in range(len(m_ens))
        if i + j > 2
    )
    btts_prob = sum(
        m_ens[i][j] * 100
        for i in range(1, len(m_ens))
        for j in range(1, len(m_ens))
    )

    st.subheader("📊 Totaux et Both Teams To Score")
    st.write(f"- Total de buts attendus : **{lam_a + lam_b:.2f}**")
    st.write(f"- Probabilité Over 2.5 : **{over25_prob:.2f}%**")
    st.write(f"- Probabilité que les deux équipes marquent : **{btts_prob:.2f}%**")

    st.subheader("📈 Probabilités 1X2 (Ensemble)")
    st.write(f"- Victoire {team_a} : **{a_win:.2f}%**")
    st.write(f"- Match nul : **{draw:.2f}%**")
    st.write(f"- Victoire {team_b} : **{b_win:.2f}%**")

    summary = {
        "team_a": team_a,
        "team_b": team_b,
        "top_scores": scores_ens[:12],
        "outcomes": {"A": a_win, "N": draw, "B": b_win},
        "lambdas": (lam_a, lam_b),
        "momentum": (mom_a, mom_b),
        "source_lambda": source_lambda,
        "odds_source": odds_source_label,
        "odds": {
            "home": use_1 if use_1 > 1 else None,
            "draw": use_X if use_X > 1 else None,
            "away": use_2 if use_2 > 1 else None,
            "over25": use_over,
            "under25": use_under,
        },
        "n_matches": (len(matches_a), len(matches_b)),
        "stats": (sa, sb),
        "repeated": (repeated_a, repeated_b),
    }
    return summary

# ============================================================
# INTERFACE STREAMLIT
# ============================================================
st.title("⚽ Prédicteur de score exact")
st.caption("1 an de matchs | API Sofascore/TheSportsDB/Bookmakers | 5 modèles | IA Gemini/GPT/Claude")

with st.expander("🔌 État des API configurées"):
    st.write("RapidAPI :", "✅ clé détectée" if RAPIDAPI_KEY else "❌ clé manquante dans Secrets")
    st.write("Sofascore :", HOST_SOFA)
    st.write("Sportsbook :", HOST_SPORTSBOOK)
    st.write("1xBet :", HOST_1XBET)
    st.write("BetMiner :", HOST_BETMINER)
    st.write("Gemini :", HOST_GEMINI)
    st.write("GPT-4o :", HOST_GPT4O)
    st.write("Claude :", HOST_CLAUDE)

for _k in ["odds_1", "odds_X", "odds_2", "odds_over", "odds_under"]:
    if _k not in st.session_state:
        st.session_state[_k] = 0.0

if "odds_fetched_info" not in st.session_state:
    st.session_state["odds_fetched_info"] = None
if "odds_fetched_error" not in st.session_state:
    st.session_state["odds_fetched_error"] = None

st.markdown("### 1. Équipes")
col1, col2 = st.columns(2)
with col1:
    team_a_input = st.text_input("Équipe A (domicile)", "Thaïlande")
with col2:
    team_b_input = st.text_input("Équipe B (extérieur)", "France")

st.markdown("### 2. Paramètres")
col3, col4 = st.columns(2)
with col3:
    weather_input = st.selectbox(
        "Météo",
        ["clear", "rain", "windy", "cold", "hot"],
        format_func=lambda x: {
            "clear": "Dégagé",
            "rain": "Pluie",
            "windy": "Venteux",
            "cold": "Froid",
            "hot": "Chaud",
        }[x],
    )
with col4:
    enable_api_input = st.checkbox("Utiliser les API réelles", value=True)

enable_auto_odds_input = st.checkbox("Récupérer automatiquement les cotes bookmakers", value=True)
enable_detailed_stats_input = st.checkbox("Récupérer les stats détaillées Sofascore (consomme du quota)", value=False)

if st.button("🔎 Récupérer automatiquement les cotes bookmakers"):
    if not team_a_input.strip() or not team_b_input.strip():
        st.warning("Saisissez d'abord les noms des deux équipes.")
    elif team_a_input.strip().lower() == team_b_input.strip().lower():
        st.warning("Les deux équipes doivent être différentes.")
    else:
        with st.spinner("Recherche des cotes auprès des bookmakers..."):
            auto_odds, auto_err = fetch_auto_odds(team_a_input.strip(), team_b_input.strip())
        if auto_odds and _odds_complete(auto_odds):
            st.session_state["odds_1"] = round(auto_odds["home"], 2)
            st.session_state["odds_X"] = round(auto_odds["draw"], 2)
            st.session_state["odds_2"] = round(auto_odds["away"], 2)
            st.session_state["odds_over"] = round(auto_odds["over25"], 2) if auto_odds.get("over25") else 0.0
            st.session_state["odds_under"] = round(auto_odds["under25"], 2) if auto_odds.get("under25") else 0.0
            st.session_state["odds_fetched_info"] = auto_odds.get("source", "API bookmaker")
            st.session_state["odds_fetched_error"] = None
            st.rerun()
        else:
            st.session_state["odds_fetched_info"] = None
            st.session_state["odds_fetched_error"] = auto_err

if st.session_state["odds_fetched_info"]:
    st.success(f"Cotes chargées automatiquement depuis : {st.session_state['odds_fetched_info']}")
if st.session_state["odds_fetched_error"]:
    st.warning(f"Cotes automatiques indisponibles : {st.session_state['odds_fetched_error']}")

with st.expander("🎲 Cotes bookmakers (remplies automatiquement ou manuellement)", expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.number_input("1 (Victoire A)", min_value=0.0, step=0.01, key="odds_1")
    c2.number_input("X (Nul)", min_value=0.0, step=0.01, key="odds_X")
    c3.number_input("2 (Victoire B)", min_value=0.0, step=0.01, key="odds_2")
    c4, c5 = st.columns(2)
    c4.number_input("Over 2.5", min_value=0.0, step=0.01, key="odds_over")
    c5.number_input("Under 2.5", min_value=0.0, step=0.01, key="odds_under")

if st.button("Prédire le score"):
    if not team_a_input.strip() or not team_b_input.strip():
        st.warning("Saisis les noms des deux équipes.")
    elif team_a_input.strip().lower() == team_b_input.strip().lower():
        st.warning("Les deux équipes doivent être différentes.")
    else:
        with st.spinner("Collecte des données, cotes et calcul en cours..."):
            result = run_prediction(
                team_a_input.strip(),
                team_b_input.strip(),
                weather_input,
                enable_api_input,
                enable_auto_odds_input,
                enable_detailed_stats_input,
                st.session_state["odds_1"],
                st.session_state["odds_X"],
                st.session_state["odds_2"],
                st.session_state["odds_over"],
                st.session_state["odds_under"],
            )
            st.session_state["last_result"] = result

if "last_result" in st.session_state:
    st.markdown("---")
    st.subheader("🤖 Analyse IA")
    provider = st.selectbox("Modèle IA", ["auto", "Gemini", "GPT-4o", "Claude 3.7 Sonnet"])
    if st.button("Générer l'analyse IA"):
        prompt = build_ai_prompt(st.session_state["last_result"])
        with st.spinner("L'IA rédige l'analyse..."):
            text, used = ai_ask(prompt, provider)
        if text:
            st.success(f"Analyse générée par {used}")
            st.write(text)
        else:
            st.warning(f"IA indisponible : {used}")
