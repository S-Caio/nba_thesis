"""Player-name normalisation, shared by every script that merges data sources on names."""
import re
from unidecode import unidecode

SUFFIXES = ["Jr.", "Jr", "I", "II", "III", "IV", "jr.", "jr", "i", "ii", "iii", "iv"]
SUFFIX_PATTERN = r"\s+(?:" + "|".join(
    re.escape(s) for s in sorted(SUFFIXES, key=len, reverse=True)
) + r")$"

# Same player spelled differently across sources. Keys must be in cleaned form
# (lowercase, no dots or apostrophes), since the lookup happens after cleaning.
SUBSTITUTIONS = {
    "nigel hayes-davis" : "nigel hayes",
    "walt lemon" : "walter lemon",
    "enes freedom" : "enes kanter",
    "amare stoudemire" : "amar'e stoudemire",
    "nene hilario" : "nene",
    "jose barea" : "jj barea",
    # NBA stats name -> Basketball-Reference name (build_bpm_table.py)
    "marcus morris sr" : "marcus morris",
    "flip murray" : "ronald murray",
    "jeffery taylor" : "jeff taylor",
    "pooh jeter" : "eugene jeter",
    "vitor faverani" : "vitor luiz faverani",
    "michael sweetney" : "mike sweetney",
    "slava medvedenko" : "stanislav medvedenko",
    "sun sun" : "sun yue",
    "vincent hunter" : "vince hunter",
}


def normalise_text(s):
    s = unidecode(str(s)).lower().strip()
    s = re.sub(r"[.'’]", "", s)             # t.j. -> tj, o'quinn -> oquinn
    s = re.sub(r"\s+", " ", s)
    s = re.sub(SUFFIX_PATTERN, "", s)
    return SUBSTITUTIONS.get(s, s)
