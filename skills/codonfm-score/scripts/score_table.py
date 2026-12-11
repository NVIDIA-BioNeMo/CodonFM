#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate a public masked-codon input CSV and join existing predictions by ID."""
import argparse
import csv
import json
from pathlib import Path
import sys


def read_variants(path, sequence_col):
    ids = []
    seen = set()
    required = {"id", sequence_col, "codon_position", "ref_codon", "alt_codon"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or required - set(fields):
            raise ValueError(f"Expected unique headers including {sorted(required)}")
        for row_number, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"Row {row_number}: malformed CSV row")
            identifier = row["id"]
            if not identifier.strip() or identifier in seen:
                raise ValueError(f"Row {row_number}: blank or duplicate ID {identifier!r}")
            sequence, ref, alt = row[sequence_col], row["ref_codon"], row["alt_codon"]
            try:
                index = int(row["codon_position"])
            except ValueError as exc:
                raise ValueError(f"Row {row_number}: codon_position must be an integer") from exc
            if (not sequence or len(sequence) % 3 or len(ref) != 3 or len(alt) != 3
                    or set(sequence + ref + alt) - set("ACGT")):
                raise ValueError(f"Row {row_number}: expected an in-frame uppercase DNA sequence and two codons")
            if index < 0 or index >= len(sequence) // 3:
                raise ValueError(f"Row {row_number}: codon_position out of range for {identifier!r}")
            if sequence[3 * index:3 * index + 3] != ref:
                raise ValueError(f"Row {row_number}: reference codon differs for {identifier!r}")
            seen.add(identifier)
            ids.append(identifier)
    if not ids:
        raise ValueError("Input contains no variants")
    return ids


def score_rows(directory, input_ids):
    import numpy as np

    def load_vector(name):
        vector = np.load(directory / f"{name}_merged.npy", allow_pickle=False)
        if vector.ndim != 1:
            raise ValueError(f"{name} must contain one value per ID, got shape {vector.shape}")
        return vector

    raw_ids = load_vector("ids")
    if raw_ids.dtype.kind not in "iuUS":
        raise ValueError("Expected integer or text prediction IDs")
    output_ids = (np.char.decode(raw_ids, "utf-8") if raw_ids.dtype.kind == "S"
                  else raw_ids.astype(str)).tolist()
    if len(output_ids) != len(set(output_ids)):
        raise ValueError("Duplicate prediction IDs")
    missing = set(input_ids) - set(output_ids)
    extra = set(output_ids) - set(input_ids)
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")
    arrays = [load_vector(name) for name in ("ref_likelihoods", "alt_likelihoods", "likelihood_ratios")]
    if any(a.shape != (len(output_ids),) or a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected one finite reference, alternate and LLR value per prediction ID")
    ref, alt, llr = arrays
    if not np.allclose(ref - alt, llr, rtol=1e-5, atol=1e-6):
        raise ValueError("Saved LLR differs from reference minus alternate log probability")
    by_id = dict(zip(output_ids, zip(ref, alt, llr)))
    return [(identifier, *by_id[identifier]) for identifier in input_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--ref-seq-col", default="ref_seq")
    parser.add_argument("--predictions", type=Path, help="Directory of merged NPYs; prints the joined CSV")
    args = parser.parse_args()
    try:
        ids = read_variants(args.csv, args.ref_seq_col)
        if args.predictions is None:
            print(json.dumps({"count": len(ids), "validated_ids": ids}))
        else:
            rows = score_rows(args.predictions, ids)
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(["id", "ref_logp", "alt_logp", "llr"])
            writer.writerows(rows)
    except (ValueError, OSError, ImportError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
