"""Text utilities: cleaning, hashing, hashtag extraction, tokenization."""
import hashlib
import html
import re
import unicodedata

_WS = re.compile(r"\s+")
_HTMLTAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
HASHTAG = re.compile(r"#([\w\u0600-\u06FF]+)")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def clean_text(raw: str) -> str:
    """Strip HTML, URLs, control chars; normalize unicode + whitespace."""
    text = html.unescape(raw or "")
    text = _HTMLTAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    return _WS.sub(" ", text).strip()


def content_hash(text: str) -> str:
    canon = _WS.sub(" ", (text or "").lower()).strip()
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def extract_hashtags(text: str) -> list[str]:
    return [m.group(1).lower() for m in HASHTAG.finditer(text or "")]


def segment_hashtag(tag: str) -> str:
    """#QuietLuxuryOutfits -> 'quiet luxury outfits'; snake/kebab handled too."""
    tag = tag.replace("_", " ").replace("-", " ")
    return _CAMEL.sub(" ", tag).lower()


def words(text: str) -> list[str]:
    return re.findall(r"[\w\u0600-\u06FF']+", (text or "").lower())
