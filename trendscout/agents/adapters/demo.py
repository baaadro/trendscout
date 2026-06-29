"""Demo adapter — deterministic synthetic multilingual stream.

Purpose: lets the ENTIRE pipeline (collection -> translation -> NLP -> trends ->
reports -> dashboard) run offline with realistic dynamics baked in:

  * 'butter yellow' + 'sheer'         -> emerging (steep growth, recent)
  * chocolate/suede/loafers/quiet-lux -> rising  (steady multi-week growth)
  * y2k / mini skirt                  -> declining
  * kaftan / takchita (MA)            -> seasonal spike (Eid window)
  * cherry red                        -> 5-day burst in the last week
  * black / denim / sneakers          -> stable baseline

Replace or disable this source in config/settings.yaml once real adapters run.
"""
from __future__ import annotations

import datetime as dt
import random
from typing import Iterable

from .base import RawItem, register

DAYS_HISTORY = 75

# (template, lang, geo)
TEMPLATES = {
    "en": [
        "Just saw the new {color} {garment} at {brand} and I'm {sent}. {style} is everything right now #{tag}",
        "The {fabric} {garment} trend is {sent} this season. Pair it with {color} for that {style} look #{tag} #fashion",
        "{brand} dropped a {color} {fabric} {garment} — absolutely {sent}. #{tag}",
        "Styling my {garment} three ways: {style} vibes, all {color}, head to toe. So {sent} #{tag}",
    ],
    "fr": [
        "Le {garment} en {fabric} {color} de chez {brand} est {sent}, très {style} #{tag}",
        "Tendance {style} confirmée : {garment} {color}, c'est {sent} cette saison #{tag} #mode",
        "J'adore le nouveau {garment} {color} — {sent} ! #{tag}",
    ],
    "ary": [
        "هاد {garment_ar} ديال {brand} {sent_ary} بزاف #{tag}",
        "had l'{garment} dyal {brand} {sent_ary} bzf, lebsa {style} #{tag}",
        "{garment_ar} {color} عجبني بزاف، {sent_ary} #{tag}",
        "lbas {style} m3a {garment} {color}... {sent_ary}! #{tag}",
    ],
    "ar": [
        "إطلالة {style} مع {garment_ar} باللون {color} — {sent_ar} #{tag}",
        "{garment_ar} من {brand} {sent_ar} هذا الموسم #{tag} #موضة",
    ],
}

GARMENT_AR = {
    "trench coat": "ترنش كوت", "kaftan": "قفطان", "takchita": "تكشيطة", "abaya": "عباية",
    "maxi skirt": "تنورة طويلة", "blazer": "بليزر", "loafers": "موكاسان",
    "mini skirt": "تنورة قصيرة", "slip dress": "فستان ساتان", "wide leg jeans": "سروال واسع",
    "ballet flats": "باليرينا", "cardigan": "كارديغان", "sneakers": "سنيكرز",
    "hoodie": "هودي", "maxi dress": "فستان طويل",
}
SENT_POS = {"en": ["obsessed", "stunning", "gorgeous", "chic", "perfect"],
            "fr": ["sublime", "magnifique", "canon", "parfait"],
            "ary": ["زوينة", "واعرة", "zwina", "wa3ra", "غزالة"],
            "ar": ["رائع", "جميل"]}
SENT_NEG = {"en": ["overrated", "tacky", "dated", "boring", "awful"],
            "fr": ["ringard", "démodé", "moche"],
            "ary": ["خايبة", "khayba", "3yana"],
            "ar": ["قبيح", "بشع"]}
BRANDS = ["Zara", "H&M", "Mango", "Shein", "Uniqlo", "Miu Miu", "The Row", "Loewe",
          "Prada", "New Balance", "Marwa", "Diamantine"]

# --- Rich Darija review corpus (DEMO SAMPLE, clearly illustrative) ------------
# Real clothing reviews are messy: sarcasm, negation, code-switching, and
# aspect-specific complaints (sizing, fabric, delivery, price, colour, seller).
# This sample exercises the classifier the way live scraped reviews would, so the
# Comment Intelligence + Darija panels show genuine nuance — not 30 happy lines.
# Tagged (text, lang) where lang in {ary, ar, mixed}. NOT real customer data.
DARIJA_REVIEWS = [
    # strong positive (+ aspects)
    ("هاد القفطان زوين بزاف، الخدمة نقية والقياس مزيان، يستاهل الفلوس", "ar"),
    ("l'qamija jat zwina bzaf, l'qyas mzyan o l'khedma naqya, ghadi n3awd nshri", "ary"),
    ("wsel f'wa9to o l'joda wa3ra, 3jbatni l'jacket bzaf", "ary"),
    ("machi khayb 3la 9bal, 3jbni l'design o l'lon", "ary"),  # negation -> positive
    ("التوصيل كان سريع والجاكيط واعر، نصحكم بيه", "ar"),
    # strong negative (+ aspects)
    ("الطوب رقيق بزاف وشفاف، ماشي بحال الصورة، خيبة", "ar"),       # fabric + colour
    ("jat sghira 3la l'qyas, kndmt 3liha, ma3jbatnich", "ary"),    # sizing, negated like
    ("l'livraison t3tlat tlat semanat o l'7anut ma kayjawebch", "ary"),  # delivery + seller
    ("ghali bzaf 3la chi 7aja rqiqa hakka, makaynach jodia", "ary"),     # price + quality
    ("الخياطة خايبة، تقدّت من أول غسلة، ندمت", "ar"),               # quality
    ("ماعجبنيش، اللون مختلف بزاف على الصورة", "ar"),                # negated like + colour
    # mixed (praise AND criticism)
    ("l'design zwin walakin l'qyas sghir o ghali chwiya", "ary"),
    ("زوينة بزاف ولكن غالية شوية والتوصيل بطيء", "ar"),
    ("lawn wa3er walakin l'khyata machi mzyana", "ary"),
    ("le tissu correct mais taille petite, déçu chwiya", "mixed"),
    ("جودة مزيانة ولكن الثمن غالي مقارنة مع السوق", "ar"),
    # sarcastic / contradictory
    ("style dyal 1990, mzyan ila bghiti tban b7al bok", "ary"),    # sarcasm
    ("صافي مزيان... 3 سيمانات فالتوصيل، شكرا بزاف", "ar"),          # sarcasm
    ("wa3ra... 7ta l'jar dyali 3yan mnha", "ary"),                 # sarcasm
    ("zwina bzaf walakin man3awdch nxriha", "ary"),                # contradictory
    ("3jbatni l'photo, fl7a9i9a 7aja okhra... khsara l'flous", "ary"),  # contradictory
    # neutral
    ("wsel l'colis, 3adi, walou khas nqolo", "ary"),
    ("القياس ستاندارد واللون عادي، لا باس", "ar"),
    ("livraison normale, produit moyen, sans plus", "mixed"),
    # more aspect-rich
    ("l'kaftan tqil chwiya walakin l'tarz dyalo naqi bzaf", "ary"),      # quality+fabric
    ("جات كبيرة على القياس، خاصني نصغّرها عند الخياط", "ar"),            # sizing
    ("color ja b7al l'photo, mabro fih, frh7t", "ary"),                  # colour positive
    ("l'vendeur 3awnni o baddel liya l'qyas bla mochkil", "ary"),        # seller positive
    ("بزاف ديال الخيط خارج، الجودة ضعيفة على الثمن", "ar"),              # quality+price
    ("ma chrit walou, ghali w l'reviews kollhom khaybin", "ary"),        # negative
]


def darija_reviews(rng, k):
    """Sample k distinct demo reviews (text, lang)."""
    k = min(k, len(DARIJA_REVIEWS))
    return rng.sample(DARIJA_REVIEWS, k) if k > 0 else []
GEO_BY_LANG = {"en": ["US", "GB", "AE", "SA"], "fr": ["FR", "MA", "BE"],
               "ary": ["MA"], "ar": ["SA", "AE", "EG", "MA"]}

# Curated REAL, openly-licensed reference photos (Wikimedia Commons). Each is served
# via Special:FilePath (stable redirect) and stored WITH its Commons source URL, so
# every gallery image is a real online image with traceable provenance — never an
# AI-generated or random placeholder. Actual retailer product shots arrive once a
# live source (Jumia/Avito/Marjane) is enabled; these keep the demo sensible offline.
from urllib.parse import quote as _q

_COMMONS_FILES = {
    "coat": "Trenchcoat worn by President Gerald R. Ford.jpg",
    "leather": "Chamois leather jacket.jpg",
    "kaftan": "Traditionnal Moroccan Caftans.jpg",
    "footwear": "Imani-bahati-unpaired-gray-nike-running-shoe.jpg",
    "red_dress": "Red Dress Collection 2009; Runway.jpg",
}


def _commons_url(bucket: str):
    fn = _q(_COMMONS_FILES[bucket].replace(" ", "_"))
    return (f"https://commons.wikimedia.org/wiki/Special:FilePath/{fn}?width=600",
            f"https://commons.wikimedia.org/wiki/File:{fn}")


def image_for(garment: str, color: str, seed: int):
    """Return (image_url, source_url) — a real, relevant, openly-licensed photo,
    chosen by garment first, then colour, so each card matches what it represents."""
    g, c = (garment or "").lower(), (color or "").lower()
    red = any(k in c for k in ("red", "cherry", "burgundy", "crimson", "wine", "maroon"))
    if "leather" in g and "jacket" in g:
        return _commons_url("leather")
    if any(k in g for k in ("kaftan", "takchita", "abaya", "caftan", "djellaba", "jellaba")):
        return _commons_url("kaftan")
    if any(k in g for k in ("sneaker", "shoe", "loafer", "boot", "heel", "trainer", "sandal")):
        return _commons_url("footwear")
    if any(k in g for k in ("trench", "coat", "blazer", "overcoat", "jacket", "cardigan", "knit")):
        return _commons_url("coat")
    if any(k in g for k in ("dress", "gown", "slip", "maxi", "skirt")):
        return _commons_url("red_dress" if red else "kaftan")
    # generic garment (jeans, cargo, shirt, hoodie...) -> choose by colour
    if red:
        return _commons_url("red_dress")
    if any(k in c for k in ("beige", "camel", "brown", "chocolate", "khaki", "tan", "butter", "yellow", "cream")):
        return _commons_url("coat")
    if any(k in c for k in ("black", "navy", "grey", "gray", "charcoal")):
        return _commons_url("leather")
    return _commons_url(["coat", "leather", "kaftan", "footwear", "red_dress"][seed % 5])

def _curve_weights(day_index: int, total: int) -> dict:
    """Per-day sampling weight for each scripted storyline. day_index: 0 = oldest."""
    t = day_index / max(total - 1, 1)            # 0..1, 1 = today
    recent = max(0.0, (t - 0.65) / 0.35)         # ramps over last ~26 days
    return {
        "emerging_butter": 0.4 + 9.0 * recent ** 2,                # steep, late
        "rising_quietlux": 1.5 + 6.0 * t,                          # steady climb
        "declining_y2k": 6.0 * (1 - t) + 0.5,                      # fades
        "seasonal_kaftan": 7.0 if 0.80 < t <= 0.97 else 0.6,       # Eid window
        "burst_cherry": 12.0 if t > 0.93 else 0.3,                 # last ~5 days
        "stable_basics": 5.0,
    }


STORYLINES = {
    "emerging_butter": dict(colors=["butter yellow"], garments=["maxi dress", "cardigan", "ballet flats"],
                            fabrics=["sheer", "satin"], styles=["coquette", "minimalist"],
                            tags=["butteryellow", "springfits"], pos=0.9),
    "rising_quietlux": dict(colors=["chocolate brown", "camel", "beige"],
                            garments=["trench coat", "loafers", "blazer", "maxi skirt"],
                            fabrics=["suede", "cashmere", "wool"], styles=["quiet luxury", "old money"],
                            tags=["quietluxury", "oldmoney"], pos=0.92),
    "declining_y2k": dict(colors=["baby blue", "blush pink", "silver"],
                          garments=["mini skirt", "cargo pants"], fabrics=["denim", "velvet"],
                          styles=["y2k"], tags=["y2k", "2000s"], pos=0.45),
    "seasonal_kaftan": dict(colors=["burgundy", "cream", "silver"],
                            garments=["kaftan", "takchita", "abaya"], fabrics=["silk", "velvet", "satin"],
                            styles=["modest fashion"], tags=["caftan", "eidoutfit", "takchita"], pos=0.95),
    "burst_cherry": dict(colors=["cherry red"], garments=["slip dress", "knee high boots", "leather jacket"],
                         fabrics=["leather", "satin"], styles=["grunge", "streetwear"],
                         tags=["cherryred", "redaesthetic"], pos=0.85),
    "stable_basics": dict(colors=["black", "white", "navy"],
                          garments=["wide leg jeans", "sneakers", "shirt", "hoodie"],
                          fabrics=["denim", "cotton", "knit"], styles=["streetwear", "minimalist", "athleisure"],
                          tags=["ootd", "basics"], pos=0.7),
}


@register("demo")
class DemoAdapter:
    def __init__(self, cfg: dict):
        self.source_id = cfg["id"]
        self.cfg = cfg

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        from ...config import as_of_datetime
        today = as_of_datetime()
        start = today - dt.timedelta(days=DAYS_HISTORY - 1)
        for i in range(DAYS_HISTORY):
            day = start + dt.timedelta(days=i)
            if day <= since:
                continue
            rng = random.Random(f"trendscout-demo-{day.date()}")  # deterministic per day
            weights = _curve_weights(i, DAYS_HISTORY)
            names, w = zip(*weights.items())
            n_docs = rng.randint(45, 70)
            for j in range(n_docs):
                story = STORYLINES[rng.choices(names, weights=w)[0]]
                lang = rng.choices(["en", "fr", "ary", "ar"], weights=[5, 3, 2.2, 1.2])[0]
                positive = rng.random() < story["pos"]
                garment = rng.choice(story["garments"])
                fields = {
                    "color": rng.choice(story["colors"]),
                    "garment": garment,
                    "garment_ar": GARMENT_AR.get(garment, garment),
                    "fabric": rng.choice(story["fabrics"]),
                    "style": rng.choice(story["styles"]),
                    "brand": rng.choice(BRANDS),
                    "tag": rng.choice(story["tags"]),
                    "sent": rng.choice((SENT_POS if positive else SENT_NEG)["en"]),
                    "sent_ary": rng.choice((SENT_POS if positive else SENT_NEG)["ary"]),
                    "sent_ar": rng.choice((SENT_POS if positive else SENT_NEG)["ar"]),
                }
                if lang == "fr":
                    fields["sent"] = rng.choice((SENT_POS if positive else SENT_NEG)["fr"])

                published = day + dt.timedelta(minutes=rng.randint(0, 600))
                geo = rng.choice(GEO_BY_LANG[lang])
                # PRODUCTS carry REAL, openly-licensed reference images (Wikimedia Commons),
                # stored with their source URL. POSTS are synthetic text for trend shape.
                # NO fabricated customer comments are emitted — comments must be REAL scraped
                # data (see ecommerce adapter + Jumia/Avito/Marjane recipes in settings.yaml).
                if rng.random() < 0.62:
                    seed = rng.randint(1, 99999)
                    img_url, src_url = image_for(garment, fields["color"], seed)
                    title = f"{fields['brand']} {fields['color'].title()} {fields['fabric'].title()} {garment.title()}"
                    purl = f"jumia-demo://product/{day.date()}/{j}"
                    yield RawItem(
                        source_id="wikimedia_commons", source_type="ecommerce",
                        url=purl, title=title,
                        text=f"{title}. {rng.choice(story['styles']).title()} {garment} in {fields['fabric']}.",
                        published_at=published, geo_country=geo, geo_confidence=0.9,
                        image_url=img_url, product_title=title,
                        price=round(rng.uniform(199, 1899), 0), currency="MAD",
                        meta={"demo": True, "kind": "product", "image_source": src_url},
                    )
                    # attach a few DEMO Darija reviews so Comment Intelligence + the
                    # Darija panels have realistic, varied input (sarcasm/negation/
                    # aspects). These are sample data, not real customer reviews.
                    # Emit only inside the 7-day window so the panels (window-scoped)
                    # show them despite global earliest-timestamp dedup.
                    if i >= DAYS_HISTORY - 7:
                        for ridx, (rtext, rlang) in enumerate(
                                darija_reviews(rng, rng.choice([0, 1, 2, 2, 3]))):
                            cpub = published + dt.timedelta(minutes=rng.randint(5, 480))
                            yield RawItem(
                                source_id="demo_seed", source_type="comment",
                                url=f"{purl}#review-{ridx}",
                                title=None, text=rtext,
                                published_at=cpub, geo_country="MA", geo_confidence=0.9,
                                is_comment=True, parent_url=purl,
                                meta={"demo": True, "kind": "comment", "sample_review": True,
                                      "lang_hint": rlang},
                            )
                else:
                    yield RawItem(
                        source_id=self.source_id,
                        source_type=rng.choice(["social_api", "blog", "magazine"]),
                        url=f"demo://{day.date()}/{j}", title=None,
                        text=rng.choice(TEMPLATES[lang]).format(**fields),
                        published_at=published, geo_country=geo, geo_confidence=0.9,
                        meta={"demo": True, "kind": "post", "synthetic": True, "lang_hint": lang},
                    )
