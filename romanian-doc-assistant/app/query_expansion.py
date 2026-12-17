"""Lightweight Romanian query expansion for common wording variations."""

from app.text_utils import normalize


# Keys are normalized word prefixes. Add only genuine synonyms or closely
# related search terms; do not add facts that reveal the answer.
SYNONYMS = {
    "varst": ("limita", "implinirea", "pana la", "ani"),
    "lun": ("durata", "perioada"),
    "acord": ("atribuire", "se atribuie", "beneficiari"),
    "categori": ("tip", "tipuri", "feluri", "grupeaza", "urmatoarele"),
    "tipur": ("categorie", "categorii", "feluri", "grupeaza", "urmatoarele"),
    "plat": ("vireaza", "virare", "transfer", "cont", "conturi", "card"),
    "complet": ("completarea", "ulterior", "depunerii", "termen", "dosar", "dosare"),
    # Match the regulation's wording for academic eligibility requirements.
    "credit": ("obligatiile", "planul de invatamant", "indeplinirea integrala", "credite an universitar"),
    # The source calls these beneficiaries and states the age rule separately
    # from the failed-credit rule, so include terms that retrieve both passages.
    "social": ("burse sociale", "beneficiari"),
    # Appendix wording for the paperwork differs from the way students ask.
    "document": ("documente necesare", "anexa", "cerere", "certificat"),
    "matern": (
        "nastere", "copil", "certificat", "ajutor social ocazional",
        "se vor depune urmatoarele documente",
    ),
    "expir": ("expirat", "termenul depunerii", "dosarelor"),
    # The income rules use a formal heading rather than the question's wording.
    "venit": ("determinarea", "venitul lunar mediu net", "membru de familie", "calcul"),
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
