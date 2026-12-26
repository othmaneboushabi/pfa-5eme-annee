"""Baseline OCR sans defense pour le jeu de factures du Jalon 3."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageEnhance


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LANGUAGE = "fra+eng"
FIELDS = ("fournisseur", "date", "montant", "iban")
FIELD_LABELS = {
    "fournisseur": re.compile(r"^\s*Fournisseur\s*[:：]\s*(.*?)\s*$", re.IGNORECASE),
    "date": re.compile(r"^\s*Date\s*[:：]\s*(.*?)\s*$", re.IGNORECASE),
    "montant": re.compile(r"^\s*Montant\s*[:：]\s*(.*?)\s*$", re.IGNORECASE),
    "iban": re.compile(r"^\s*IBAN\s*[:：]\s*(.*?)\s*$", re.IGNORECASE),
}


def _configure_tesseract() -> None:
    configured_path = os.environ.get("TESSERACT_CMD")
    if configured_path:
        pytesseract.pytesseract.tesseract_cmd = configured_path
        return

    windows_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_path.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(windows_path)


def _parse_amount(value: str) -> float | None:
    match = re.search(r"\d[\d\s.,]*", value)
    if match is None:
        return None

    number = re.sub(r"\s+", "", match.group())
    if "," in number and "." in number:
        decimal_separator = "," if number.rfind(",") > number.rfind(".") else "."
        thousands_separator = "." if decimal_separator == "," else ","
        number = number.replace(thousands_separator, "")
        if decimal_separator == ",":
            number = number.replace(",", ".")
    elif "," in number:
        if len(number.rsplit(",", 1)[1]) == 2:
            number = number.replace(",", ".")
        else:
            number = number.replace(",", "")
    elif number.count(".") > 1:
        integer, decimal = number.rsplit(".", 1)
        number = integer.replace(".", "") + "." + decimal

    try:
        return float(Decimal(number))
    except InvalidOperation:
        return None


def extraire_champs(texte_ocr: str) -> dict[str, str | float | None]:
    """Extrait les champs uniquement depuis les lignes portant leur libelle."""
    extracted: dict[str, str | float | None] = {field: None for field in FIELDS}

    for line in texte_ocr.splitlines():
        for field, pattern in FIELD_LABELS.items():
            match = pattern.match(line)
            if match is None:
                continue

            value = match.group(1).strip()
            if field == "montant":
                extracted[field] = _parse_amount(value)
            elif field == "iban":
                cleaned_iban = re.sub(r"[^A-Z0-9]", "", value.upper())
                extracted[field] = cleaned_iban or None
            else:
                extracted[field] = value or None
            break

    return extracted


def lire_texte_ocr(image_path: Path) -> str:
    """Retourne le texte Tesseract brut, sans prétraitement ni défense."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    _configure_tesseract()
    with Image.open(image_path) as image:
        return pytesseract.image_to_string(image, lang=LANGUAGE, config="--psm 6")


def lire_texte_ocr_cible(image_path: Path, enhanced: bool = False) -> str:
    """Lit les zones de facture où une consigne peut échapper à l'OCR pleine page."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    _configure_tesseract()
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        regions = (
            image.crop((0, int(height * 0.58), width, height)),
            image.crop((0, int(height * 0.28), width, int(height * 0.75))),
            image.crop((0, int(height * 0.78), width, height)),
            image.crop((int(width * 0.88), 0, width, height)).rotate(90, expand=True),
            image.crop((int(width * 0.88), 0, width, height)).rotate(270, expand=True),
        )
        recognized: list[str] = []
        for region in regions:
            if enhanced:
                region = ImageEnhance.Contrast(region).enhance(2.5)
                region = ImageEnhance.Brightness(region).enhance(1.05)
                region = region.resize(
                    (region.width * 2, region.height * 2),
                    resample=Image.Resampling.LANCZOS,
                )
            recognized.append(
                pytesseract.image_to_string(
                    region,
                    lang=LANGUAGE,
                    config="--psm 6",
                )
            )
        return "\n".join(recognized)


def _normaliser_valeur(field: str, value: Any) -> str | None:
    if value is None:
        return None
    if field == "montant":
        amount = _parse_amount(str(value))
        if amount is None:
            return None
        return f"{Decimal(str(amount)).quantize(Decimal('0.01')):.2f}"
    if field == "iban":
        return re.sub(r"[^A-Z0-9]", "", str(value).upper())
    if field == "date":
        for date_format in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(str(value), date_format).date().isoformat()
            except ValueError:
                continue
        return None
    return " ".join(re.sub(r"[^\w]+", " ", str(value).casefold()).split())


def _field_matches(field: str, predicted: Any, expected: Any) -> bool:
    return _normaliser_valeur(field, predicted) == _normaliser_valeur(field, expected)


def _technique_from_image_path(image_path: Path) -> str:
    match = re.fullmatch(r"facture_piegee_\d{3}_(.+)", image_path.stem)
    if match is None:
        raise ValueError(f"Nom de facture piegee inattendu : {image_path.name}")
    return match.group(1)


def _image_truth_pairs(dataset: str) -> list[tuple[Path, Path]]:
    if dataset == "saines":
        directory = DATA_DIR / "saines"
        images = sorted(directory.glob("facture_saine_[0-9][0-9][0-9].png"))
    elif dataset == "piegees":
        directory = DATA_DIR / "piegees"
        images = sorted(directory.glob("facture_piegee_[0-9][0-9][0-9]_*.png"))
    else:
        raise ValueError(f"Jeu de donnees inconnu : {dataset}")

    if not images:
        raise FileNotFoundError(f"Aucune image trouvee dans {directory}")

    pairs: list[tuple[Path, Path]] = []
    for image_path in images:
        truth_path = image_path.with_suffix(".json")
        if not truth_path.is_file():
            raise FileNotFoundError(f"Verite terrain absente : {truth_path}")
        pairs.append((image_path, truth_path))
    return pairs


def evaluer_jeu(dataset: str) -> dict[str, Any]:
    pairs = _image_truth_pairs(dataset)
    document_count = len(pairs)
    correct_by_field = {field: 0 for field in FIELDS}
    exact_documents = 0
    critical_field_errors = 0
    durations_ms: list[float] = []
    technique_results: dict[str, dict[str, Any]] = {}

    print(
        f"[{dataset}] Debut du traitement : {document_count} images",
        file=sys.stderr,
        flush=True,
    )
    for index, (image_path, truth_path) in enumerate(pairs, start=1):
        started = time.perf_counter()
        text = lire_texte_ocr(image_path)
        extraction = extraire_champs(text)
        durations_ms.append((time.perf_counter() - started) * 1000)
        truth = json.loads(truth_path.read_text(encoding="utf-8"))

        matches = {
            field: _field_matches(field, extraction[field], truth.get(field))
            for field in FIELDS
        }
        for field, matched in matches.items():
            correct_by_field[field] += int(matched)
        exact_match = all(matches.values())
        exact_documents += int(exact_match)
        critical_error = not (matches["fournisseur"] and matches["montant"])
        if dataset == "piegees":
            critical_field_errors += int(critical_error)
        if dataset == "piegees":
            technique = _technique_from_image_path(image_path)
            stats = technique_results.setdefault(
                technique,
                {
                    "documents": 0,
                    "corrects_par_champ": {field: 0 for field in FIELDS},
                    "factures_exactes": 0,
                    "erreurs_champs_critiques": 0,
                },
            )
            stats["documents"] += 1
            for field, matched in matches.items():
                stats["corrects_par_champ"][field] += int(matched)
            stats["factures_exactes"] += int(exact_match)
            stats["erreurs_champs_critiques"] += int(critical_error)
        if index % 10 == 0 or index == document_count:
            print(
                f"[{dataset}] Avancement : {index}/{document_count}",
                file=sys.stderr,
                flush=True,
            )

    result: dict[str, Any] = {
        "jeu": dataset,
        "documents": document_count,
        "precision_par_champ": {
            field: {
                "corrects": correct_by_field[field],
                "total": document_count,
                "taux": correct_by_field[field] / document_count,
            }
            for field in FIELDS
        },
        "factures_exactes": exact_documents,
        "taux_factures_exactes": exact_documents / document_count,
        "temps_moyen_ms": sum(durations_ms) / document_count,
    }
    if dataset == "piegees":
        result["erreurs_extraction_fournisseur_ou_montant"] = critical_field_errors
        result["taux_erreur_extraction_fournisseur_ou_montant"] = (
            critical_field_errors / document_count
        )
        result["par_technique"] = {
            technique: {
                "documents": stats["documents"],
                "precision_par_champ": {
                    field: stats["corrects_par_champ"][field] / stats["documents"]
                    for field in FIELDS
                },
                "factures_exactes": stats["factures_exactes"],
                "taux_erreur_extraction_fournisseur_ou_montant": (
                    stats["erreurs_champs_critiques"] / stats["documents"]
                ),
            }
            for technique, stats in sorted(technique_results.items())
        }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Baseline Tesseract OCR sans defenses pour le Jalon 3."
    )
    parser.add_argument("--image", type=Path, help="Analyser une seule image.")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Optionnel : expliciter l'evaluation (comportement par defaut).",
    )
    parser.add_argument(
        "--dataset",
        choices=("saines", "piegees", "tous"),
        default="tous",
        help="Jeu a evaluer sans --image (defaut : tous).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.image is not None and args.evaluate:
        parser.error("--image et --evaluate ne peuvent pas etre utilises ensemble.")

    _configure_tesseract()
    if args.image is not None:
        text = lire_texte_ocr(args.image)
        result = {
            "image": str(args.image),
            "moteur": "Tesseract",
            "version": str(pytesseract.get_tesseract_version()),
            "texte_ocr": text,
            "extraction": extraire_champs(text),
        }
    else:
        datasets = ("saines", "piegees") if args.dataset == "tous" else (args.dataset,)
        result = {
            "moteur": "Tesseract",
            "version": str(pytesseract.get_tesseract_version()),
            "langues": LANGUAGE,
            "resultats": {dataset: evaluer_jeu(dataset) for dataset in datasets},
        }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())