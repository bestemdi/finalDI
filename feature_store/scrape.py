"""Обогащение датасета через web scraping.

1) sensor_dictionary: физический смысл 21 датчика C-MAPSS (справочник из публикации NASA).
2) web_enrichment: текст по теме (турбовентиляторные двигатели) со страниц Wikipedia.

Запуск:  python -m feature_store.scrape
"""
import requests
import os
from bs4 import BeautifulSoup

URLS = ["https://en.wikipedia.org/wiki/Turbofan", "https://en.wikipedia.org/wiki/Prognostics"]
HEADERS = {"User-Agent": "pm-course-project/1.0 (educational)"}

SENSORS = [
    ("s1", "T2", "Total temperature at fan inlet", "R"),
    ("s2", "T24", "Total temperature at LPC outlet", "R"),
    ("s3", "T30", "Total temperature at HPC outlet", "R"),
    ("s4", "T50", "Total temperature at LPT outlet", "R"),
    ("s5", "P2", "Pressure at fan inlet", "psia"),
    ("s6", "P15", "Total pressure in bypass-duct", "psia"),
    ("s7", "P30", "Total pressure at HPC outlet", "psia"),
    ("s8", "Nf", "Physical fan speed", "rpm"),
    ("s9", "Nc", "Physical core speed", "rpm"),
    ("s10", "epr", "Engine pressure ratio (P50/P2)", "-"),
    ("s11", "Ps30", "Static pressure at HPC outlet", "psia"),
    ("s12", "phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    ("s13", "NRf", "Corrected fan speed", "rpm"),
    ("s14", "NRc", "Corrected core speed", "rpm"),
    ("s15", "BPR", "Bypass ratio", "-"),
    ("s16", "farB", "Burner fuel-air ratio", "-"),
    ("s17", "htBleed", "Bleed enthalpy", "-"),
    ("s18", "Nf_dmd", "Demanded fan speed", "rpm"),
    ("s19", "PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    ("s20", "W31", "HPT coolant bleed", "lbm/s"),
    ("s21", "W32", "LPT coolant bleed", "lbm/s"),
]


def parse_page(html, max_paragraphs=8):
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else ""
    body = soup.select_one("#mw-content-text") or soup
    paras = []
    for p in body.find_all("p"):
        t = p.get_text(" ", strip=True)
        if len(t) > 40:
            paras.append(t)
        if len(paras) >= max_paragraphs:
            break
    return title, " ".join(paras)


def _fetch(u):
    try:
        r = requests.get(u, headers=HEADERS, timeout=20)
        r.raise_for_status()
        return r.text
    except requests.RequestException:
        local = os.path.join("data", "samples", u.rsplit("/", 1)[-1] + ".html")
        if os.path.exists(local):
            with open(local, encoding="utf-8") as f:
                return f.read()
        raise


def scrape(urls=URLS):
    res = []
    for u in urls:
        title, text = parse_page(_fetch(u))
        res.append((u, title, text))
    return res


def save(conn, pages):
    with conn.cursor() as cur:
        for s in SENSORS:
            cur.execute("INSERT INTO sensor_dictionary VALUES (%s,%s,%s,%s) "
                        "ON CONFLICT (sensor) DO UPDATE SET symbol=EXCLUDED.symbol, "
                        "description=EXCLUDED.description, unit=EXCLUDED.unit", s)
        for u, t, x in pages:
            cur.execute("INSERT INTO web_enrichment (source_url, title, text) VALUES (%s,%s,%s)", (u, t, x))
    conn.commit()


if __name__ == "__main__":
    from .db import get_conn
    c = get_conn()
    try:
        pages = scrape()
        save(c, pages)
        print("pages:", len(pages), "sensors:", len(SENSORS))
    finally:
        c.close()
