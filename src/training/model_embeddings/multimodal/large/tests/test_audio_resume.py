"""Exercise embedded audio and resume without a Hub download."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import soundfile as sf
except ImportError:
    sf = None


@unittest.skipIf(sf is None, "requires the multimodal/large download dependency group")
class AudioResumeTest(unittest.TestCase):
    def test_embedded_stereo_and_existing_file(self) -> None:
        import numpy as np
        from datasets import Dataset

        from src.training.model_embeddings.multimodal.large import download_data

        sample = io.BytesIO()
        stereo = np.column_stack((np.full(8000, 0.5), np.zeros(8000)))
        sf.write(sample, stereo, 8000, format="WAV")
        source = Dataset.from_dict(
            {
                "audio": [
                    {"bytes": b"already processed", "path": None},
                    {"bytes": sample.getvalue(), "path": "not-local.wav"},
                ],
                "raw_text": ["existing", "new"],
            }
        )
        with tempfile.TemporaryDirectory() as directory, patch.object(
            download_data, "load_dataset", return_value=source
        ):
            root = Path(directory)
            audio = root / "audio"
            audio.mkdir()
            previous = audio / "voxpopuli_000000.wav"
            sf.write(previous, np.zeros(16000), 16000)
            original = previous.read_bytes()
            cache = root / "records.jsonl"

            def build():
                return download_data.build_audio_records(
                    directory, "voxpopuli", 0, source_cache=str(cache)
                )

            records = build()
            self.assertEqual(
                [r["positive"]["value"] for r in records], ["existing", "new"]
            )
            self.assertEqual(previous.read_bytes(), original)
            data, rate = sf.read(records[1]["query"]["value"])
            self.assertEqual((data.shape, rate), ((16000,), 16000))
            np.testing.assert_allclose(data[500:-500], 0.25, atol=0.001)
            self.assertEqual(build(), records)
            cached = [json.loads(line) for line in cache.read_text().splitlines()]
            self.assertEqual(
                [r["positive"] for r in cached], [r["positive"] for r in records]
            )
