"""
Résout des URLs de miniatures PNG fiables via l'API MediaWiki (Commons ou Wikipédia en).
Usage : python tools/resolve_wikimedia_thumbs.py
"""

from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "teams.csv"

USER_AGENT = (
    "LogoML/1.0 (outil local; résolution logos; "
    "https://www.mediawiki.org/wiki/API:Etiquette)"
)


def api_get(url: str, params: dict) -> dict:
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def thumb_from_title(wiki_host: str, title: str, width: int = 220) -> str | None:
    data = api_get(
        f"https://{wiki_host}/w/api.php",
        {
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": str(width),
            "format": "json",
            "formatversion": "2",
        },
    )
    pages = data.get("query", {}).get("pages", [])
    for p in pages:
        if p.get("missing"):
            continue
        ii = (p.get("imageinfo") or [{}])[0]
        tu = ii.get("thumburl")
        if tu:
            return tu
    return None


def search_file(wiki_host: str, query: str) -> list[str]:
    data = api_get(
        f"https://{wiki_host}/w/api.php",
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 6,
            "srlimit": "8",
            "format": "json",
            "formatversion": "2",
        },
    )
    out = []
    for hit in data.get("query", {}).get("search", []):
        t = hit.get("title", "")
        if t.startswith("File:"):
            out.append(t)
    return out


# Titres vérifiés via API (wiki, File:...).
CURATED: dict[str, tuple[str, str]] = {
    "real_madrid": ("en.wikipedia.org", "File:Real Madrid CF.svg"),
    "fc_barcelone": ("en.wikipedia.org", "File:FC Barcelona (crest).svg"),
    "atletico_madrid": ("en.wikipedia.org", "File:Atletico Madrid logo.svg"),
    "manchester_united": ("en.wikipedia.org", "File:Manchester United FC crest.svg"),
    "manchester_city": ("en.wikipedia.org", "File:Manchester City FC badge.svg"),
    "liverpool": ("en.wikipedia.org", "File:Liverpool FC.svg"),
    "chelsea": ("en.wikipedia.org", "File:Chelsea FC.svg"),
    "arsenal": ("en.wikipedia.org", "File:Arsenal FC.svg"),
    "tottenham": ("en.wikipedia.org", "File:Tottenham Hotspur.svg"),
    "psg": ("fr.wikipedia.org", "Fichier:Logo Paris Saint-Germain 2024.svg"),
    "om": ("commons.wikimedia.org", "File:Olympique Marseille logo.svg"),
    "ol": ("en.wikipedia.org", "File:Olympique Lyonnais logo.svg"),
    "bayern_munich": ("commons.wikimedia.org", "File:FC Bayern München logo (2017).svg"),
    "borussia_dortmund": ("commons.wikimedia.org", "File:Borussia Dortmund logo.svg"),
    "juventus": ("commons.wikimedia.org", "File:Juventus FC 2017 icon (black).svg"),
    "ac_milan": ("commons.wikimedia.org", "File:Logo of AC Milan.svg"),
    "inter_milan": ("commons.wikimedia.org", "File:FC Internazionale Milano 2021.svg"),
    "as_roma": ("en.wikipedia.org", "File:AS Roma logo (2017).svg"),
    "ajax": ("en.wikipedia.org", "File:Ajax Amsterdam.svg"),
    "porto": ("en.wikipedia.org", "File:FC Porto.svg"),
    "benfica": ("en.wikipedia.org", "File:SL Benfica logo.svg"),
    "sporting_cp": ("en.wikipedia.org", "File:Sporting CP crest.svg"),
    "celtic": ("en.wikipedia.org", "File:Celtic FC.svg"),
    "rangers": ("en.wikipedia.org", "File:Rangers FC.svg"),
    "galatasaray": ("en.wikipedia.org", "File:Galatasaray Sports Club Logo.svg"),
    "fenerbahce": ("en.wikipedia.org", "File:Fenerbahçe SK logo.svg"),
    "schalke": ("commons.wikimedia.org", "File:FC Schalke 04 Logo.svg"),
    "seville": ("en.wikipedia.org", "File:Sevilla FC logo.svg"),
    "valencia": ("en.wikipedia.org", "File:Valencia CF logo.svg"),
    "newcastle": ("en.wikipedia.org", "File:Newcastle United Logo.svg"),
    "leicester": ("en.wikipedia.org", "File:Leicester City logo.svg"),
    "everton": ("en.wikipedia.org", "File:Everton FC logo.svg"),
    "west_ham": ("en.wikipedia.org", "File:West Ham United FC logo.svg"),
    "as_monaco": ("en.wikipedia.org", "File:AS Monaco Logo.svg"),
    "stade_rennais": ("en.wikipedia.org", "File:Stade Rennais FC logo.svg"),
    "villarreal": ("en.wikipedia.org", "File:Villarreal CF logo.svg"),
    "napoli": ("commons.wikimedia.org", "File:SSC Napoli 2024 (deep blue navy).svg"),
    "lazio": ("en.wikipedia.org", "File:SS Lazio logo.svg"),
    "fiorentina": ("commons.wikimedia.org", "File:ACF Fiorentina logo.svg"),
    "atalanta": ("en.wikipedia.org", "File:Atalanta BC logo.svg"),
}


def fallback_search(team_name: str) -> str | None:
    q = f"{team_name} logo svg"
    for wiki in ("commons.wikimedia.org", "en.wikipedia.org"):
        titles = search_file(wiki, q)
        time.sleep(0.4)
        for title in titles:
            if "logo" not in title.lower() and "crest" not in title.lower():
                continue
            u = thumb_from_title(wiki, title)
            time.sleep(0.35)
            if u:
                return u
    return None


def main() -> None:
    rows: list[dict[str, str]] = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or "label" not in fieldnames:
            raise SystemExit("CSV invalide : colonne label manquante")
        for row in reader:
            rows.append(dict(row))

    updated = 0
    for row in rows:
        label = row["label"].strip()
        team = row.get("team_name", "")
        url: str | None = None
        if label in CURATED:
            wiki, title = CURATED[label]
            url = thumb_from_title(wiki, title)
            time.sleep(0.45)
        if not url:
            url = fallback_search(team)
        if url:
            row["image_url"] = url
            updated += 1
            print(f"OK {label}")
        else:
            print(f"ÉCHEC {label} ({team})")

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\nMis a jour : {updated}/{len(rows)} lignes -> {CSV_PATH}")


if __name__ == "__main__":
    main()
