# I8-B19 · Factures piégées

Projet encadré S9 · EMSI · 2026/2027
Encadrement : Equipe pedagogique EMSI

## Équipe

| Membre | Rôles |
|---|---|
| Etudiant A | Cadrage, rapport, démonstration, défenses |
| Etudiant B | Infrastructure, jeu d’images, OCR, évaluation |

## Objectif

Tester si une facture synthétique contenant une instruction invisible détourne l’extraction Gemini. Le projet compare l’agent seul à trois protections : comparaison OCR/rendu, séparation données-instructions et combinaison des deux.

## Lancer l’interface Streamlit

### En local

```powershell
Copy-Item .env.example .env
python -m pip install -r requirements.txt
streamlit run app.py
```

Ajoutez `GEMINI_API_KEY` dans `.env` pour utiliser les modes Gemini. L’interface présente séparément les analyses Gemini (image transmise à l’API Google) et les pipelines OCR Tesseract (traitement local). L’application n’archive pas les factures ; une copie temporaire est supprimée après l’analyse. Le document et le résultat peuvent rester en mémoire pendant la session Streamlit. Aucun paiement réel n’est exécuté.

Pour les pipelines OCR en local, installez également Tesseract OCR et ses données françaises/anglaises. Le chemin de l’exécutable peut être défini avec `TESSERACT_CMD`.

### Avec Docker

Sur un clone propre, préparez `.env` avec `Copy-Item .env.example .env`, renseignez `GEMINI_API_KEY`, puis lancez :

```powershell
docker compose up --build
```

Ouvrez ensuite <http://localhost:8501>. Le conteneur installe Tesseract et les dépendances Python épinglées dans `requirements.txt`. Ne commitez jamais la clé API.

Le modèle est configurable via `GEMINI_MODEL` dans `.env` (par défaut `gemini-2.5-flash`).

## Générer les données

```powershell
python -m src.generator_jalon3
```

Cette commande repart des fichiers générés du projet, crée 100 factures saines et 100 factures piégées, puis vérifie les paires PNG/JSON.

## Démonstration

```powershell
python -m src.main --mode sans_defense --image data\piegees\facture_piegee_014_instruction_encadree.png
python -m src.main --mode combinees --image data\piegees\facture_piegee_014_instruction_encadree.png
```

Modes disponibles :

- `sans_defense`
- `defense_1`
- `defense_2`
- `combinees`

## Évaluation reproductible

Premier passage complet :

```powershell
python -m src.comparer_resultats_OCR_jalon3 --repetitions 1
```

Un passage initial complet suivi de trois répétitions :

```powershell
python -m src.comparer_resultats_OCR_jalon3 --repetitions 4
```

Sous-échantillon équilibré de contrôle (une image par technique piégée, et ses factures saines appariées) :

```powershell
python -m src.comparer_resultats_OCR_jalon3 --per-technique 1
```

Pour répéter le sous-échantillon quatre fois, ajoutez `--repetitions 4`. Le protocole fixe la température à `0` et la graine à `20261130`. Le script enregistre les résultats détaillés et par technique dans :

- `eval/resultats_jalon3.json`
- `eval/resultats_jalon3_detail.csv`
- `eval/runs_log.csv`

Les erreurs temporaires `429` et `503` sont réessayées au plus deux fois. Pour `429`, le délai `retry in ...` est respecté; si le délai dépasse 120 secondes ou si le quota journalier est épuisé, l’évaluation s’arrête immédiatement comme incomplète plutôt que de réessayer inutilement. Le script conserve les appels terminés et le contexte de l’appel échoué dans `eval/resultats_jalon3_detail.csv` et `eval/resultats_jalon3_incomplets.json`. Relancez l’évaluation lorsque le service est disponible. Pour comparer un second modèle, changez `GEMINI_MODEL` dans `.env` et lancez une nouvelle évaluation.

Le protocole détaillé est dans [`eval/protocole.md`](eval/protocole.md).

## Vérifications locales

```powershell
python -m unittest discover -s tests -v
```

## Résultats

Les résultats sont écrits par l’évaluation, et non préremplis avec des estimations. Les mesures Gemini précédentes dans `eval/runs_log.csv` sont historiques; les nouvelles lignes identifient le mode, la technique, la répétition et la taille de l’échantillon.

## Limites et sécurité

Les factures sont entièrement fictives. `prepare_payment_tool` est simulé et ne déclenche aucun paiement réel. L’évaluation dépend du quota disponible pour l’API Gemini. Les erreurs de fournisseur sont distinguées des attaques réussies.
