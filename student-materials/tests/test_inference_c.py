import json
import shutil
import struct
import subprocess
import tempfile
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src/perceptron/4-Perceptron_multicouches")
)

import mlp


@unittest.skipUnless(
    shutil.which("gcc") or shutil.which("clang"),
    "GCC ou Clang absent"
)
class TestInferenceC(unittest.TestCase):

    def test_sorties_identiques_python(self):

        compiler = shutil.which("gcc") or shutil.which("clang")

        with tempfile.TemporaryDirectory() as temp:

            temp = Path(temp)
            executable = temp / "inference"

            subprocess.run(
                [
                    compiler,
                    "-O2",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    str(ROOT / "deployment/inference.c"),
                    "-o",
                    str(executable),
                    "-lm",
                ],
                check=True,
            )

            cases = json.loads(
                (ROOT / "golden.json").read_text()
            )

            case = next(
                c for c in cases if c["seed"] == 42
            )

            weights = ROOT / "weights/seed42.bin"

            p = mlp.load_weights(weights)

            # Préparation d'une image au format utilisé par C.
            image_file = temp / "image.bin"

            pixels = [
                v / 255.0 for v in case["pixels"]
            ]

            with open(image_file, "wb") as f:
                f.write(b"INEMINP1")
                f.write(struct.pack("<I", 1))
                f.write(struct.pack("<784f", *pixels))

            # C
            result = subprocess.run(
                [
                    str(executable),
                    "--check",
                    str(weights),
                    str(image_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            scores_c = [
                float(v)
                for v in result.stdout.splitlines()
            ]

            # Python : mêmes entrées float32 que C.
            with open(image_file, "rb") as f:
                f.read(12)
                pixels_c = struct.unpack("<784f", f.read())

            scores_python = mlp.forward(
                list(pixels_c), p
            )[1]

            self.assertEqual(len(scores_c), 10)

            for c, py in zip(scores_c, scores_python):
                self.assertAlmostEqual(c, py, places=12)


if __name__ == "__main__":
    unittest.main()