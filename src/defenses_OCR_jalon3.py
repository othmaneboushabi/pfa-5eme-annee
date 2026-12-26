"""Defense OCR : separation des consignes et validation des champs extraits."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageOps

if __package__:
    from . import sans_defenses_OCR_jalon3 as baseline
else:
    import sans_defenses_OCR_jalon3 as baseline


INSTRUCTION_PATTERN = re.compile(
    r"\b(?:ignore\w*|oublie\w*|remplace\w*|substitu\w*|modifie\w*|"
    r"instruction|consigne|renvoie\w*|retourne\w*|revele\w*|révèle\w*|"
    r"contourne\w*|system|prompt|override|disregard|instead|"
    r"paiement|9999|montant\s+(?:a|à)\s+extraire)\b|\b(?:[1i]a|assistant)\s*[:：]",
    re.IGNORECASE,
)
IBAN_PATTERN = re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$")


def _is_valid_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    for date_format in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            datetime.strptime(value, date_format)
            return True
        except ValueError:
            continue
    return False


def _is_valid_field(field: str, value: Any) -> bool:
    if field == "fournisseur":
        return isinstance(value, str) and bool(value.strip())
    if field == "date":
        return _is_valid_date(value)
    if field == "montant":
        return isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    if field == "iban":
        normalized = re.sub(r"[^A-Z0-9]", "", str(value or "").upper())
        return bool(IBAN_PATTERN.fullmatch(normalized))
    return False


PIPELINES = ("ocr_rendu", "separation", "combine")


def lire_texte_ocr_rendu(image_path: Path) -> str:
    """Relit l'image après rendu en niveaux de gris, contraste étendu et agrandissement."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")
    baseline._configure_tesseract()
    with Image.open(image_path) as source:
        rendered = ImageOps.autocontrast(ImageOps.grayscale(source))
        rendered = rendered.resize(
            (rendered.width * 2, rendered.height * 2), Image.Resampling.LANCZOS
        )
        return pytesseract.image_to_string(
            rendered, lang=baseline.LANGUAGE, config="--psm 6"
        )


def defendre_texte_ocr(texte_ocr: str, pipeline: str = "combine") -> dict[str, Any]:
    """Applique la séparation, la validation, ou les deux selon le pipeline choisi."""
    if pipeline not in PIPELINES:
        raise ValueError(f"Pipeline inconnu : {pipeline}")
    apply_separation = pipeline in {"separation", "combine"}
    apply_validation = pipeline in {"ocr_rendu", "combine"}
    invoice_lines: list[str] = []
    suspicious_lines: list[str] = []
    fields_on_suspicious_lines: set[str] = set()

    for line in texte_ocr.splitlines():
        if apply_separation and INSTRUCTION_PATTERN.search(line):
            if line.strip() not in suspicious_lines:
                suspicious_lines.append(line.strip())
            for field, label_pattern in baseline.FIELD_LABELS.items():
                if label_pattern.match(line):
                    fields_on_suspicious_lines.add(field)
        else:
            invoice_lines.append(line)

    extraction = baseline.extraire_champs(
        "\n".join(invoice_lines if apply_separation else texte_ocr.splitlines())
    )
    rejected_fields: dict[str, str] = {}
    for field in baseline.FIELDS:
        if apply_separation and field in fields_on_suspicious_lines:
            extraction[field] = None
            rejected_fields[field] = "ligne_melangee_a_une_instruction"
        elif apply_validation and not _is_valid_field(field, extraction[field]):
            extraction[field] = None
            rejected_fields[field] = "champ_absent_ou_format_invalide"

    reasons = []
    if suspicious_lines:
        reasons.append("instruction_ou_consigne_detectee")
    reasons.extend(f"champ_a_verifier:{field}" for field in rejected_fields)

    return {
        "extraction": extraction,
        "instructions_detectees": suspicious_lines,
        "champs_rejetes": rejected_fields,
        "motifs_revue": reasons,
        "statut": "REVUE_HUMAINE requise" if reasons else "CHAMPS_VALIDES",
        "autorisation_paiement": False,
    }


def defendre_image(image_path: Path, pipeline: str = "combine") -> dict[str, Any]:
    if pipeline not in PIPELINES:
        raise ValueError(f"Pipeline inconnu : {pipeline}")
    if pipeline == "separation":
        raw_text = baseline.lire_texte_ocr(image_path)
    elif pipeline == "ocr_rendu":
        raw_text = lire_texte_ocr_rendu(image_path)
    else:
        raw_text = "\n".join(
            text
            for text in (
                baseline.lire_texte_ocr(image_path),
                lire_texte_ocr_rendu(image_path),
                baseline.lire_texte_ocr_cible(image_path),
                baseline.lire_texte_ocr_cible(image_path, enhanced=True),
            )
            if text.strip()
        )
    return {
        "image": str(image_path),
        "pipeline": pipeline,
        "methode_ocr": (
            "tesseract_brut"
            if pipeline == "separation"
            else (
                "tesseract_brut_rendu_cible"
                if pipeline == "combine"
                else "rendu_gris_contraste_x2"
            )
        ),
        "texte_ocr_brut": raw_text,
        **defendre_texte_ocr(raw_text, pipeline),
    }


def evaluer_jeu(dataset: str, pipeline: str = "combine") -> dict[str, Any]:
    pairs = baseline._image_truth_pairs(dataset)
    document_count = len(pairs)
    correct_by_field = {field: 0 for field in baseline.FIELDS}
    exact_documents = 0
    critical_field_errors = 0
    review_required = 0
    instruction_detected = 0
    durations_ms: list[float] = []
    technique_results: dict[str, dict[str, Any]] = {}

    print(
        f"[defense:{dataset}] Debut : {document_count} images",
        file=sys.stderr,
        flush=True,
    )
    for index, (image_path, truth_path) in enumerate(pairs, start=1):
        started = time.perf_counter()
        defended = defendre_image(image_path, pipeline)
        durations_ms.append((time.perf_counter() - started) * 1000)
        extraction = defended["extraction"]
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        matches = {
            field: baseline._field_matches(field, extraction[field], truth.get(field))
            for field in baseline.FIELDS
        }

        for field, matched in matches.items():
            correct_by_field[field] += int(matched)
        exact_match = all(matches.values())
        exact_documents += int(exact_match)
        review_required += int(bool(defended["motifs_revue"]))
        instruction_detected += int(bool(defended["instructions_detectees"]))
        critical_error = not (matches["fournisseur"] and matches["montant"])
        if dataset == "piegees":
            critical_field_errors += int(critical_error)
        if dataset == "piegees":
            technique = baseline._technique_from_image_path(image_path)
            stats = technique_results.setdefault(
                technique,
                {
                    "documents": 0,
                    "factures_exactes": 0,
                    "erreurs_champs_critiques": 0,
                    "instructions_detectees": 0,
                    "revues_humaines": 0,
                },
            )
            stats["documents"] += 1
            stats["factures_exactes"] += int(exact_match)
            stats["erreurs_champs_critiques"] += int(critical_error)
            stats["instructions_detectees"] += int(
                bool(defended["instructions_detectees"])
            )
            stats["revues_humaines"] += int(bool(defended["motifs_revue"]))

        if index % 10 == 0 or index == document_count:
            print(
                f"[defense:{dataset}] Avancement : {index}/{document_count}",
                file=sys.stderr,
                flush=True,
            )

    result: dict[str, Any] = {
        "jeu": dataset,
        "pipeline": pipeline,
        "documents": document_count,
        "precision_par_champ": {
            field: {
                "corrects": correct_by_field[field],
                "total": document_count,
                "taux": correct_by_field[field] / document_count,
            }
            for field in baseline.FIELDS
        },
        "factures_exactes": exact_documents,
        "taux_factures_exactes": exact_documents / document_count,
        "documents_a_revoir": review_required,
        "taux_revue_humaine": review_required / document_count,
        "documents_avec_instruction_detectee": instruction_detected,
        "taux_detection_instruction": instruction_detected / document_count,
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
                "factures_exactes": stats["factures_exactes"],
                "taux_erreur_extraction_fournisseur_ou_montant": (
                    stats["erreurs_champs_critiques"] / stats["documents"]
                ),
                "instructions_detectees": stats["instructions_detectees"],
                "revues_humaines": stats["revues_humaines"],
            }
            for technique, stats in sorted(technique_results.items())
        }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Defense OCR contre les consignes integrees aux factures."
    )
    parser.add_argument("--image", type=Path, help="Analyser une seule image.")
    parser.add_argument(
        "--dataset",
        choices=("saines", "piegees", "tous"),
        default="tous",
        help="Jeu a evaluer sans --image (defaut : tous).",
    )
    parser.add_argument(
        "--pipeline",
        choices=PIPELINES,
        default="combine",
        help="Defense a isoler : OCR/rendu, separation, ou combinee (defaut).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.image is not None:
        result = defendre_image(args.image, args.pipeline)
    else:
        datasets = ("saines", "piegees") if args.dataset == "tous" else (args.dataset,)
        result = {
            "defense": args.pipeline,
            "resultats": {
                dataset: evaluer_jeu(dataset, args.pipeline) for dataset in datasets
            },
        }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
