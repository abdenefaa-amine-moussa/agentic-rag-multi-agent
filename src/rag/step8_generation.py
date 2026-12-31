"""ÉTAPE 8 - ANSWER GENERATION : générer une réponse contextualisée avec un LLM et citer les sources.

LLM : Groq API (modèle défini par GROQ_MODEL dans .env, par défaut openai/gpt-oss-120b).
Fonctions principales : generate_answer() (appel du LLM), extract_citations() (sources utilisées),
is_refusal() (détection de l'insuffisance d'information).
"""
from __future__ import annotations

import re

import config
from .models import RetrievedChunk


def generate_answer(messages: list[dict], model: str = config.GROQ_MODEL) -> str:
    """Appelle le LLM Groq. La clé API est lue dans l'environnement (.env), jamais dans le code."""
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY manquante : copiez .env.example en .env et renseignez votre clé.")
    from groq import Groq
    client = Groq(api_key=config.GROQ_API_KEY)
    kwargs = {}
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}     # réponses plus rapides
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=config.LLM_TEMPERATURE,
        max_completion_tokens=config.LLM_MAX_TOKENS,
        **kwargs,
    )
    return normalize_citations((completion.choices[0].message.content or "").strip())


def normalize_citations(answer: str) -> str:
    """Certains modèles écrivent 【2】 ou [1, 2] : on ramène tout au format [1][2]."""
    answer = answer.replace("【", "[").replace("】", "]")
    return re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)+)\]",
                  lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), answer)


def is_refusal(answer: str) -> bool:
    """Vrai si le LLM a signalé que le corpus ne permet pas de répondre."""
    return config.NO_ANSWER_TOKEN in answer.upper().replace(" ", "_")


def extract_citations(answer: str, retrieved: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Retourne les chunks réellement cités ([n]) dans la réponse, dans l'ordre d'apparition."""
    by_rank = {c.rank: c for c in retrieved}
    cited: list[RetrievedChunk] = []
    for number in re.findall(r"\[(\d+)\]", answer):
        chunk = by_rank.get(int(number))
        if chunk and chunk not in cited:
            cited.append(chunk)
    return cited