# tests.py - Unit Tests for RadAI Debugging

import unittest
from PIL import Image
import os
import urllib.request
from io import BytesIO

# Import app functions (assume app.py is importable)
from app import validate_xray, classify_disease, detect_ood, process_image

class TestRadAIDebug(unittest.TestCase):
    def setUp(self):
        """Set up test images."""
        self.valid_images = []
        self.invalid_images = []

        # Assume 5 valid X-rays at ./data/valid_xrays/
        valid_dir = './data/valid_xrays/'
        if os.path.exists(valid_dir):
            for fname in os.listdir(valid_dir)[:5]:
                if fname.lower().endswith(('.png', '.jpg')):
                    self.valid_images.append(Image.open(os.path.join(valid_dir, fname)).convert('RGB'))

        # 5 invalid images (posters)
        invalid_urls = [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Poster_for_The_Matrix.jpg/320px-Poster_for_The_Matrix.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0e/College_poster.jpg/320px-College_poster.jpg",
            "https://example.com/poster1.jpg",  # Add real URLs
            "https://example.com/poster2.jpg",
            "https://example.com/poster3.jpg"
        ]
        for url in invalid_urls:
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    img_data = response.read()
                img = Image.open(BytesIO(img_data)).convert('RGB')
                self.invalid_images.append(img)
            except:
                # Skip if URL fails
                pass

    def test_valid_images_accepted(self):
        """Test that valid X-rays are processed without rejection."""
        for img in self.valid_images:
            with self.subTest(img=img):
                validation = validate_xray(img)
                self.assertTrue(validation["is_valid_xray"], f"Valid image rejected: {validation}")

                disease_result, _ = classify_disease(img)
                self.assertIsNone(disease_result, f"Disease classification failed on valid image")

    def test_invalid_images_rejected(self):
        """Test that invalid images are rejected at validation."""
        for img in self.invalid_images:
            with self.subTest(img=img):
                validation = validate_xray(img)
                self.assertFalse(validation["is_valid_xray"], f"Invalid image accepted: {validation}")

                result = process_image("Chest X-ray", img)
                self.assertIn("rejected", result[0], f"Invalid image not rejected in full pipeline")

    def test_anatomical_check(self):
        """Test anatomical validation (placeholder, needs seg model)."""
        # Assume seg model loaded
        for img in self.valid_images[:2]:
            # Placeholder: check if lung area > 0.1
            pass  # Implement if seg added

    def test_ood_detection(self):
        """Test OOD detection on low-confidence outputs."""
        # Simulate logits with low entropy
        import torch
        logits = torch.tensor([[0.1, 0.1, 0.8]])  # High entropy
        ood_result = detect_ood(logits)
        self.assertIsNotNone(ood_result, "OOD not detected on uncertain logits")

    def test_full_pipeline(self):
        """Test full pipeline for valid image."""
        for img in self.valid_images[:1]:
            result = process_image("Chest X-ray", img)
            self.assertNotIn("rejected", result[0], f"Valid image rejected in pipeline: {result[0]}")
            self.assertIn("Radiology Report", result[1], f"Report not generated for valid image")

if __name__ == "__main__":
    unittest.main()
