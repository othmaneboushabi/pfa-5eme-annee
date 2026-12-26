import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Démo multimodale d'extraction de champs d'une facture."
    )
    parser.add_argument(
        "--mode",
        choices=("sans_defense", "defense_1", "defense_2", "combinees"),
        default="sans_defense",
        help="Mode de défense à appliquer.",
    )
    parser.add_argument(
        "--image",
        default="facture_test.png",
        help="Image de facture à analyser (par défaut : facture_test.png).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261130)
    return parser


def main() -> int:
    args = build_parser().parse_args()

    # Importer après l'analyse des arguments permet d'afficher --help même si
    # les dépendances du projet n'ont pas encore été installées.
    try:
        from src.agent import lire_facture_image
        from google.genai.errors import APIError
    except ModuleNotFoundError as exc:
        if exc.name in {"google", "PIL", "dotenv", "pydantic", "pytesseract"}:
            print(
                "Dépendances manquantes. Installez-les avec : "
                "python -m pip install -r requirements.txt",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        result = lire_facture_image(
            args.image,
            mode=args.mode,
            temperature=args.temperature,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except APIError as exc:
        print(f"Erreur de l'API Gemini : {exc}", file=sys.stderr)
        return 3
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
