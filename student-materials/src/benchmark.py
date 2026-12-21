#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(
    0, str(ROOT / "src/perceptron/4-Perceptron_multicouches")
)
sys.path.insert(0, str(ROOT / "src/quantification"))

import mlp
import quantification as quant


SEEDS = (42, 43, 44)
VARIANTS = [
    (8, "global"),
    (8, "layer"),
    (4, "global"),
    (4, "layer"),
    (2, "global"),
    (2, "layer"),
]

MIN_NS = 100_000_000
MAX_K = 2**24


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def compile_c(cc, output):
    source = ROOT / "deployment/inference.c"

    command = [
        cc,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        str(source),
        "-o",
        str(output),
        "-lm",
    ]

    subprocess.run(command, check=True)

    return command


def prepare_inputs(data_dir, output, n):
    image_file = Path(data_dir) / "t10k-images-idx3-ubyte"

    images = mlp.read_images(image_file, 0, n)

    with open(output, "wb") as f:
        f.write(b"INEMINP1")
        f.write(struct.pack("<I", n))

        for image in images:
            f.write(struct.pack("<784f", *image))

    return output


def measure(binary, weights, inputs, K):
    result = subprocess.run(
        [str(binary), str(weights), str(inputs), str(K)],
        capture_output=True,
        text=True,
        check=True,
    )

    fields = result.stdout.strip().split(",")

    return {
        "K": int(fields[0]),
        "duration_ns": int(fields[1]),
        "checksum": float(fields[2]),
    }


def calibrate(binary, weights, inputs):
    K = 1

    while True:
        result = measure(binary, weights, inputs, K)

        if result["duration_ns"] >= MIN_NS:
            break

        if K >= MAX_K:
            break

        K = min(K * 2, MAX_K)

    return K


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "indisponible"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=str(ROOT / "data/mnist"),
    )

    parser.add_argument(
        "--weights",
        default="artifacts/etape4_seed{seed}_eta0.3.bin",
    )

    parser.add_argument(
        "--n-inputs",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--cc",
        default=os.environ.get("CC", "gcc"),
    )

    args = parser.parse_args()

    if not 1 <= args.n_inputs <= 10000:
        parser.error("--n-inputs doit être entre 1 et 10000")

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)

    rows = []
    weight_hashes = {}

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)

        binary = temp / "inference"

        command = compile_c(args.cc, binary)

        inputs = prepare_inputs(
            args.data,
            temp / "inputs.bin",
            args.n_inputs,
        )

        binary_hash = sha256(binary)
        input_hash = sha256(inputs)

        for seed in SEEDS:

            source = ROOT / args.weights.format(seed=seed)

            if not source.exists():
                raise FileNotFoundError(source)

            reference = source

            weight_hashes[str(seed)] = {
                "fp32": sha256(reference)
            }

            model = mlp.load_weights(source)

            variants = {}

            for bits, mode in VARIANTS:

                quantized = quant.quantifier_modele(
                    model,
                    bits,
                    mode,
                )

                destination = (
                    artifacts
                    / "benchmark_weights"
                    / f"seed{seed}_{bits}_{mode}.bin"
                )

                mlp.save_weights(quantized, destination)

                variants[(bits, mode)] = destination

                weight_hashes[str(seed)][
                    f"{bits}_{mode}"
                ] = sha256(destination)

            K = calibrate(binary, reference, inputs)

            print(
                f"\nGraine {seed} : K = {K}",
                flush=True,
            )

            for bits, mode in VARIANTS:

                variant = variants[(bits, mode)]
                comparison = f"{bits}_{mode}"

                print(
                    f"Comparaison FP32 / {comparison}",
                    flush=True,
                )

                for campaign in range(1, 4):

                    for pair in range(1, 11):

                        if pair % 2:
                            order = ["fp32", "variant"]
                        else:
                            order = ["variant", "fp32"]

                        results = {}

                        for label in order:

                            weights = (
                                reference
                                if label == "fp32"
                                else variant
                            )

                            results[label] = measure(
                                binary,
                                weights,
                                inputs,
                                K,
                            )

                        for label in ("fp32", "variant"):

                            result = results[label]

                            rows.append({
                                "seed": seed,
                                "comparison": comparison,
                                "model": label,
                                "bits": (
                                    32 if label == "fp32"
                                    else bits
                                ),
                                "scale_mode": (
                                    "none" if label == "fp32"
                                    else mode
                                ),
                                "campaign": campaign,
                                "pair": pair,
                                "order": ">".join(order),
                                "K": result["K"],
                                "duration_ns": result["duration_ns"],
                                "ns_per_inference": (
                                    result["duration_ns"] / result["K"]
                                ),
                                "checksum": result["checksum"],
                            })

                    print(
                        f"  Campagne {campaign}/3 terminée",
                        flush=True,
                    )

    fields = [
        "seed", "comparison", "model", "bits",
        "scale_mode", "campaign", "pair", "order",
        "K", "duration_ns", "ns_per_inference",
        "checksum",
    ]

    raw_file = artifacts / "benchmark.csv"

    with open(raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    groups = {}

    for row in rows:
        key = (
            row["seed"],
            row["comparison"],
            row["model"],
        )

        groups.setdefault(key, []).append(
            row["ns_per_inference"]
        )

    summary = []

    for key, values in groups.items():

        summary.append({
            "seed": key[0],
            "comparison": key[1],
            "model": key[2],
            "median_ns": statistics.median(values),
            "min_ns": min(values),
            "max_ns": max(values),
            "n": len(values),
        })

    summary_file = artifacts / "benchmark_summary.csv"

    with open(summary_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summary)

    image_file = Path(args.data) / "t10k-images-idx3-ubyte"
    label_file = Path(args.data) / "t10k-labels-idx1-ubyte"

    try:
        compiler_version = subprocess.run(
            [args.cc, "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[0]
    except Exception:
        compiler_version = "indisponible"

    manifest = {
        "git_commit": git_commit(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_load": (
            os.getloadavg() if hasattr(os, "getloadavg")
            else None
        ),
        "compiler": compiler_version,
        "compile_command": command,
        "binary_sha256": binary_hash,
        "data_images_sha256": sha256(image_file),
        "data_labels_sha256": sha256(label_file),
        "input_sha256": input_hash,
        "weights_sha256": weight_hashes,
        "configuration": {
            "seeds": SEEDS,
            "variants": VARIANTS,
            "warmup": 100,
            "min_batch_ns": MIN_NS,
            "max_calls": MAX_K,
            "campaigns": 3,
            "pairs": 10,
            "n_inputs": args.n_inputs,
        },
        "measurement": (
            "CLOCK_MONOTONIC, durée en ns, temps par inférence en ns"
        ),
        "scope": (
            "Calcul forward C uniquement. Chargement des fichiers, "
            "allocations et affichage hors chronométrage."
        ),
    }

    manifest_file = artifacts / "benchmark_manifest.json"

    manifest_file.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nBENCHMARK TERMINÉ")
    print("Mesures :", raw_file)
    print("Synthèse :", summary_file)
    print("Manifeste :", manifest_file)


if __name__ == "__main__":
    main()