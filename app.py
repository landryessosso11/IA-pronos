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
        ("/teams/events/last/0", {}),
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
    o
