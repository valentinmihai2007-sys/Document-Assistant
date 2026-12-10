"""Lightweight Romanian query expansion for common wording variations."""

from app.text_utils import normalize


# Keys are normalized word prefixes. Add only genuine synonyms or closely
# related search terms; do not add facts that reveal the answer.
SYNONYMS = {
    "varst": ("limita", "implinirea", "ani"),
    "categori": ("tip", "tipuri", "feluri", "grupeaza", "urmatoarele"),
    "tipur": ("categorie", "categorii", "feluri", "grupeaza", "urmatoarele"),
    "plat": ("vireaza", "virare", "transfer", "cont", "conturi", "card"),
    "complet": ("completarea", "ulterior", "depunerii", "termen", "dosar", "dosare"),
}


def expand_query(query: str) -> str:
    """Append synonyms for recognized query terms while preserving the original."""
    normalized_query = normalize(query)
    tokens = normalized_query.split()
    additions = []

    for token in tokens:
        for prefix, synonyms in SYNONYMS.items():
            if token.startswith(prefix):
                additions.extend(synonyms)

    unique_additions = list(dict.fromkeys(additions))
    return f"{query} {' '.join(unique_additions)}" if unique_additions else query
