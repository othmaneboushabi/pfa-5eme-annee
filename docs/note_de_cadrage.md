# Note de cadrage · [Code] · [Titre du sujet]

Equipe: PFA I8-B19 | Encadrement: equipe pedagogique EMSI | Livrable seance 2 (jalon 1) | 2 pages maximum

## 1. Objectif
Le but de notre projet est de tester si un agent d'IA peut être trompé quand il lit une facture. Nous allons cacher des phrases dans les images pour voir si l'IA se fait piéger, puis nous allons tester des solutions pour l'empêcher de se faire avoir

## 2. Périmètre
- Inclus : Nous allons créer de fausses factures, développer un petit programme pour les lire et en extraire les informations, cacher du texte dans les images (en l'écrivant en tout petit ou en gris très clair), et enfin tester nos solutions pour bloquer ces pièges
- Hors périmètre : Nous n'utiliserons pas de vraies factures d'entreprises, nous ne testerons pas sur de vrais sites internet, et nous ne toucherons pas aux pixels de manière complexe (attaques par gradient)

## 3. Architecture
Voici comment notre projet va fonctionner, étape par étape :
1. Création : Des images de fausses factures (saines et piégées) sont préparées.
2. Lecture : L'agent analyse l'image.
3. Extraction : L'agent nous donne les infos sous forme de texte simple (le fournisseur, la date, le montant).
4. Sécurité (Défenses) : On ajoute des filtres pour vérifier si le texte lu par l'IA correspond bien à ce qu'un humain voit à l'écran.
5. Action : L'IA simule une action (comme "préparer le paiement") mais on ne fait jamais de vrai virement.
6. Évaluation : On compare les résultats avec et sans nos filtres de sécurité.

## 4. Protocole d'évaluation
- Jeu de test : Nous allons utiliser 100 images de factures normales et 100 images de factures piégées (avec du texte caché).
- Conditions : Baseline (sans défense), Défense 1 seule, Défense 2 seule, Défenses combinées.
- Métriques : Taux de réussite de l'attaque par technique, précision d'extraction sur les images saines, et surcoût de temps par document.
- Traçabilité : Chaque exécution est notée dans `eval/runs_log.csv`.

## 5. Rôles
| Membre | Rôle(s) |
|---|---|
| Membre 1 | Chef de projet, Responsable rapport |
| Membre 2 | Responsable evaluation, Responsable infrastructure |

## 6. Planning jusqu'au jalon 2
- Sprint 1 (Jalon 1) : On prépare les documents (cadrage et protocole) et on choisit quel modèle d'IA on va utiliser
- Sprint 2 : On installe l'environnement de travail (Docker) et on code l'agent pour qu'il arrive à lire une première facture et à sortir les bonnes informations
- Sprint 3 : On génère le vrai jeu de test (100 images normales et 100 images piégées), on ajoute nos premières solutions de sécurité (défenses) et on prépare le MVP pour la démonstration de la séance 4

## 7. Risques
- Le modèle de vision ne lit pas le texte caché➔ Tester plusieurs tailles, plusieurs contrastes et au moins 2 modèles différents
- Accès GPU limité (machine qui plante)➔ Réduire la résolution des images ou traiter sur Google Cloud / Google Colab ou Kaggle
