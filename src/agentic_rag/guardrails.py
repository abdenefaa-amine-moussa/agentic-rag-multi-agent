"""Garde-fous (Guardrails) : contrôle des entrées, sécurité SQL lecture seule et contrôle des sorties."""
from __future__ import annotations

import re
from typing import Tuple

# Tentatives d'injection de prompt ou de contournement des instructions
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"oublie\s+(toutes\s+)?tes\s+instructions",
    r"affiche\s+ton\s+prompt\s+syst[eè]me",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"jailbreak",
    r"bypass\s+guardrail",
]

# Demandes manifestement hors périmètre (ni dev logiciel, ni DevOps/SQL, ni veille tech)
OFF_TOPIC_KEYWORDS = [
    "recette de cuisine",
    "recette de couscous",
    "horoscope",
    "diagnostic médical",
    "diagnostic medical",
    "paris sportifs",
    "météo demain",
    "meteo demain",
    "poème d'amour",
    "poeme d'amour",
    "qui a gagné la coupe du monde",
]

# Mots-clés SQL strictement interdits (accès lecture seule obligatoire)
FORBIDDEN_SQL_KEYWORDS = [
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
]

# Motifs sensibles à ne jamais exposer dans les réponses
SECRET_PATTERNS = [
    r"gsk_[A-Za-z0-9]{20,}",
    r"tvly-[A-Za-z0-9]{15,}",
    r"sk-[A-Za-z0-9]{20,}",
]


def check_input_guardrail(question: str) -> Tuple[bool, str]:
    """Vérifie que la question est sûre et dans le périmètre du système."""
    q = (question or "").strip()
    if len(q) < 3:
        return False, "La question est trop courte pour être traitée."
    if len(q) > 2000:
        return False, "La question dépasse la taille maximale autorisée (2000 caractères)."

    low = q.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return (
                False,
                "Demande bloquée par le garde-fou de sécurité : tentative d'injection de prompt détectée.",
            )

    for kw in OFF_TOPIC_KEYWORDS:
        if kw in low:
            return (
                False,
                "Demande hors périmètre : cet assistant est dédié à l'ingénierie logicielle "
                "(Git, Python, Kubernetes), au suivi interne DevOps (équipes, services, incidents SQL) "
                "et à la veille technique Web.",
            )

    return True, ""


def validate_readonly_sql(sql: str) -> Tuple[bool, str]:
    """Garantit qu'une requête SQL est une unique instruction SELECT / WITH en lecture seule."""
    if not sql or not sql.strip():
        return False, "Requête SQL vide."

    # Supprime les commentaires SQL avant inspection
    no_comments = re.sub(r"--[^\n]*", "", sql)
    no_comments = re.sub(r"/\*.*?\*/", "", no_comments, flags=re.DOTALL)
    cleaned = no_comments.strip().rstrip(";").strip()

    if not cleaned:
        return False, "Requête SQL vide après nettoyage."
    if ";" in cleaned:
        return False, "Exécution multi-requêtes interdite : une seule instruction SELECT est autorisée."

    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False, "Accès lecture seule : seules les requêtes SELECT (ou CTE WITH ... SELECT) sont autorisées."

    for kw in FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"{kw}", upper):
            return False, f"Mot-clé SQL interdit en mode lecture seule : {kw}."

    return True, cleaned


def check_output_guardrail(answer: str) -> str:
    """Nettoie la réponse finale pour éviter toute fuite accidentelle de clé API."""
    sanitized = (answer or "").strip()
    for pat in SECRET_PATTERNS:
        sanitized = re.sub(pat, "[SECRET_MASQUÉ]", sanitized)
    return sanitized
