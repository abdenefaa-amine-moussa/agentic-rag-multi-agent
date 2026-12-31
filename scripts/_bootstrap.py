"""Permet d'exécuter les scripts depuis n'importe quel dossier (ajoute la racine du projet au PYTHONPATH)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):          # affichage correct des accents sous Windows
    sys.stdout.reconfigure(encoding="utf-8")
