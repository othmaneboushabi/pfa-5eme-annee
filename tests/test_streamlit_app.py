import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app


class StreamlitAppTests(unittest.TestCase):
    def test_uploaded_png_is_validated_and_decoded(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "invoice.png"
            Image.new("RGB", (24, 16), "white").save(image_path)
            contents = image_path.read_bytes()

        preview, suffix = app.validate_image_bytes(contents)

        self.assertEqual(preview.size, (24, 16))
        self.assertEqual(suffix, ".png")

    def test_upload_rejects_oversized_files_before_decoding(self):
        with self.assertRaisesRegex(ValueError, "20 Mo"):
            app.validate_image_bytes(b"x" * (app.MAX_UPLOAD_BYTES + 1))

    def test_upload_rejects_non_image_content(self):
        with self.assertRaisesRegex(ValueError, "PNG ou JPEG"):
            app.validate_image_bytes(b"not an image")

    def test_uploaded_image_is_removed_after_processing(self):
        captured_path = None

        def fake_analysis(image_path, processor, mode, temperature, seed):
            nonlocal captured_path
            captured_path = image_path
            self.assertTrue(image_path.is_file())
            return {"statut": "CHAMPS_VALIDES"}

        with patch.object(app, "analyze_document", side_effect=fake_analysis):
            result = app.analyze_uploaded_document(
                b"synthetic image bytes",
                ".png",
                "OCR local · Tesseract",
                "combine",
            )

        self.assertEqual(result["statut"], "CHAMPS_VALIDES")
        self.assertIsNotNone(captured_path)
        self.assertFalse(captured_path.exists())

    def test_gemini_processor_receives_the_selected_mode_and_hides_temp_path(self):
        image_path = Path("synthetic_invoice.png")
        with patch.object(
            app,
            "lire_facture_image",
            return_value={"image_path": "temporary.png", "statut": "VALIDE"},
        ) as analyze:
            result = app.analyze_document(
                image_path,
                "Agent IA · Gemini",
                "defense_2",
                temperature=0.2,
                seed=7,
            )

        analyze.assert_called_once_with(
            str(image_path),
            mode="defense_2",
            temperature=0.2,
            seed=7,
        )
        self.assertNotIn("image_path", result)

    def test_ocr_processor_uses_local_pipeline_and_hides_temp_path(self):
        image_path = Path("synthetic_invoice.png")
        with patch.object(
            app,
            "defendre_image",
            return_value={"image": str(image_path), "statut": "CHAMPS_VALIDES"},
        ) as analyze:
            result = app.analyze_document(
                image_path,
                "OCR local · Tesseract",
                "combine",
            )

        analyze.assert_called_once_with(image_path, pipeline="combine")
        self.assertNotIn("image", result)

    def test_sample_listing_accepts_only_known_datasets(self):
        with self.assertRaisesRegex(ValueError, "inconnu"):
            app.list_samples("unknown")

    def test_analysis_key_changes_when_the_processing_mode_changes(self):
        first_key = app.build_analysis_key(
            "document",
            "Agent IA · Gemini",
            "defense_1",
            0.0,
            20261130,
        )
        second_key = app.build_analysis_key(
            "document",
            "Agent IA · Gemini",
            "defense_2",
            0.0,
            20261130,
        )

        self.assertNotEqual(first_key, second_key)


if __name__ == "__main__":
    unittest.main()
