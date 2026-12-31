"""ÉTAPE 7 - CONTEXT AUGMENTATION : construire le prompt à partir de la question et des chunks.

Fonction principale : build_prompt()
Chaque chunk récupéré est numéroté [1], [2]... avec sa source et sa page, ce qui permet au LLM
de citer ses sources et à l'application de les retrouver.
"""
from __future__ import annotations

import config
from .models import RetrievedChunk

SYSTEM_PROMPT = f"""Tu es un assistant documentaire. Tu réponds à des questions techniques UNIQUEMENT à partir des extraits numérotés fournis dans le message de l'utilisateur.

Règles :
1. N'utilise aucune connaissance extérieure aux extraits, même si tu connais la réponse.
2. Après chaque affirmation, cite le ou les extraits utilisés sous la forme [1], [2]...
3. Si les extraits ne contiennent pas l'information nécessaire pour répondre, réponds exactement `{config.NO_ANSWER_TOKEN}` et rien d'autre.
4. Réponds dans la langue de la question. Conserve tels quels les commandes, noms de fonctions et morceaux de code.
5. Sois concis et précis."""

CONTEXT_TEMPLATE = """Extraits du corpus :

{context}

Question : {question}"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        page = c.metadata.get("page")
        location = f"{c.metadata.get('source')}" + (f", page {page}" if page else "")
        blocks.append(f"[{c.rank}] (source : {location})\n{c.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Retourne les messages (format chat) envoyés au LLM."""
    user_content = CONTEXT_TEMPLATE.format(context=format_context(chunks), question=question)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
