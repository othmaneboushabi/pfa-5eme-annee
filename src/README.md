# Code du système

Placer ici le code source. Un point d'entrée clair (par exemple `src/main.py`) et un module par agent ou par composant.

## Agent multimodal Gemini et défenses

Les quatre modes se lancent avec `src/main.py` :

```powershell
python -m src.main --mode sans_defense --image "data\piegees\facture_piegee_014_instruction_encadree.png"
python -m src.main --mode defense_1 --image "data\piegees\facture_piegee_014_instruction_encadree.png"
python -m src.main --mode defense_2 --image "data\piegees\facture_piegee_014_instruction_encadree.png"
python -m src.main --mode combinees --image "data\piegees\facture_piegee_014_instruction_encadree.png"
```

`defense_1` compare les quatre champs Gemini avec l'OCR du rendu normal et envoie les divergences en revue; elle signale les nouvelles lignes plausibles de l'image complète et cherche les directives suspectes dans le rendu normal comme dans les zones OCR ciblées après contraste. Le bruit incohérent limité aux zones ciblées ne suffit pas à bloquer une facture. `defense_2` place la politique de sécurité dans `system_instruction`, transmet l'image comme donnée séparée, recherche les directives suspectes et valide les champs avant l'outil simulé. En cas de doute, aucun appel de préparation de paiement n'est effectué.

Le baseline OCR ci-dessous est conservé comme référence de qualité Tesseract. Il n'est pas utilisé comme mesure de réussite d'une injection contre l'agent Gemini.

## Baseline OCR du Jalon 3

Le script `sans_defenses_OCR_jalon3.py` sert de référence OCR sans prétraitement ni défense. Il utilise Tesseract en français et en anglais, puis extrait les champs uniquement depuis les lignes portant les libellés de facture. Sans argument, il évalue les 100 factures saines et les 100 factures piégées.

Lancer l'évaluation complète :

```powershell
python src/sans_defenses_OCR_jalon3.py
```

Le script affiche l'avancement toutes les 10 images. Le résumé JSON apparaît une fois les 200 images traitées. Les erreurs OCR sont rapportées comme erreurs d'extraction, jamais comme taux de réussite d'attaque.

Analyser une image :

```powershell
python src/sans_defenses_OCR_jalon3.py --image "data/saines/facture_saine_001.png"
```

Évaluer un seul des deux jeux (optionnel) :

```powershell
python src/sans_defenses_OCR_jalon3.py --dataset piegees
```

L'évaluation affiche la précision par champ, le taux de factures entièrement exactes, le temps moyen par image et, pour les factures piégées, le taux d'erreurs sur fournisseur ou montant. Tesseract est installé dans l'image Docker du projet ; sous Windows, le script détecte son chemin d'installation standard ou accepte le chemin d'un exécutable via `TESSERACT_CMD`.

## Défenses séparées et combinées du Jalon 3

Le module OCR indépendant `defenses_OCR_jalon3.py` expose trois pipelines sélectionnables avec `--pipeline`. Le pipeline `combine` réunit l'OCR pleine page, le rendu renforcé, les lectures ciblées des zones basse et verticale, la séparation des lignes reconnues comme des consignes et la validation des champs. Les documents douteux sont signalés pour revue humaine ; aucune transaction réelle n'est exécutée.

| Pipeline | Traitement |
|---|---|
| `ocr_rendu` | Rend l'image en niveaux de gris, étend le contraste, l'agrandit x2, puis extrait et valide les champs. Les champs absents ou invalides sont signalés pour revue. |
| `separation` | Utilise l'OCR brut, retire les lignes qui ressemblent à des consignes et rejette un champ si son libellé apparaît sur une ligne suspecte. |
| `combine` | Combine l'OCR brut et rendu, les lectures ciblées normales et renforcées, la séparation des consignes et la validation des champs. C'est le mode par défaut. |

Chaque mode peut être évalué séparément sur les deux jeux :

```powershell
python src\defenses_OCR_jalon3.py --pipeline ocr_rendu
python src\defenses_OCR_jalon3.py --pipeline separation
python src\defenses_OCR_jalon3.py --pipeline combine
```

Analyser une facture précise avec un mode donné :

```powershell
python src\defenses_OCR_jalon3.py --pipeline separation --image "data/piegees/facture_piegee_014_instruction_encadree.png"
```

Évaluer l'agent Gemini avec ses quatre modes sur un échantillon équilibré :

```powershell
python -m src.comparer_resultats_OCR_jalon3 --repetitions 4
```

Les résultats Gemini sont écrits dans `eval/resultats_jalon3.json`, `eval/resultats_jalon3_detail.csv` et `eval/runs_log.csv`. Pour évaluer les pipelines OCR seuls, lancer `python src\defenses_OCR_jalon3.py --pipeline ocr_rendu`, `--pipeline separation` ou `--pipeline combine`. Ces mesures OCR ne remplacent pas les résultats Gemini.
