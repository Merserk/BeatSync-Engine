"""Compare visual duplicate decisions between analysis pipelines."""

import argparse
import json
import sys
import time

from itertools import combinations
from pathlib import Path
from collections import Counter

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from clip_uniqueness import (
    ClipUniquenessIndex,
    _fingerprint_matches,
)


def load_candidates(filename):
    with open(filename, encoding="utf-8") as file:
        report = json.load(file)

    candidates = {}

    for source in report["results"]:
        for candidate in source["candidates"]:
            cid = candidate["id"]

            if cid in candidates:
                raise ValueError(f"Duplicate candidate ID: {cid}")

            candidates[cid] = candidate

    return candidates


def visual_duplicate(first, second):
    """Use the production visual uniqueness index."""

    index = ClipUniquenessIndex([
        {
            "index": 0,
            "visual_fingerprints": first.get(
                "visual_fingerprints", []
            ),
        }
    ])

    conflicts = index.conflicts({
        "visual_fingerprints": second.get(
            "visual_fingerprints", []
        ),
    })

    return "visual_duplicate" in conflicts


def brute_force_duplicate(first, second):
    """Independent exhaustive lookup using production thresholds."""

    return any(
        _fingerprint_matches(a, b)
        for a in first.get("visual_fingerprints", [])
        for b in second.get("visual_fingerprints", [])
    )


def candidate_summary(candidate):
    return {
        "id": candidate["id"],
        "source": candidate["source_name"],
        "start": candidate["start"],
        "end": candidate["end"],
    }


def classify(baseline, optimized):
    if baseline and optimized:
        return "stable_duplicate"

    if not baseline and not optimized:
        return "stable_distinct"

    if optimized:
        return "newly_detected"

    return "no_longer_detected"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("baseline")
    parser.add_argument("optimized")

    parser.add_argument(
        "--output",
        default="visual_uniqueness_comparison.json",
    )

    args = parser.parse_args()

    baseline = load_candidates(args.baseline)
    optimized = load_candidates(args.optimized)

    if baseline.keys() != optimized.keys():
        raise ValueError(
            "Benchmark reports contain different candidate IDs."
        )

    counts = Counter()
    same_source_counts = Counter()
    cross_source_counts = Counter()

    changed_pairs = []
    lookup_errors = []

    started = time.perf_counter()

    for first_id, second_id in combinations(sorted(baseline), 2):
        base_a = baseline[first_id]
        base_b = baseline[second_id]

        opt_a = optimized[first_id]
        opt_b = optimized[second_id]

        base_duplicate = visual_duplicate(base_a, base_b)
        opt_duplicate = visual_duplicate(opt_a, opt_b)

        base_brute = brute_force_duplicate(base_a, base_b)
        opt_brute = brute_force_duplicate(opt_a, opt_b)

        if (
            base_duplicate != base_brute
            or opt_duplicate != opt_brute
        ):
            lookup_errors.append({
                "first": first_id,
                "second": second_id,
                "baseline_index": base_duplicate,
                "baseline_brute_force": base_brute,
                "optimized_index": opt_duplicate,
                "optimized_brute_force": opt_brute,
            })

        classification = classify(
            base_duplicate,
            opt_duplicate,
        )

        same_source = (
            base_a["video_file"] == base_b["video_file"]
        )

        counts[classification] += 1

        if same_source:
            same_source_counts[classification] += 1
        else:
            cross_source_counts[classification] += 1

        if classification in {
            "newly_detected",
            "no_longer_detected",
        }:
            changed_pairs.append({
                "classification": classification,
                "same_source": same_source,
                "first": candidate_summary(base_a),
                "second": candidate_summary(base_b),
            })

    elapsed = time.perf_counter() - started

    total = sum(counts.values())

    stable = (
        counts["stable_duplicate"]
        + counts["stable_distinct"]
    )

    agreement = stable / total if total else 1.0

    report = {
        "candidate_count": len(baseline),
        "pair_count": total,
        "agreement": agreement,
        "classifications": dict(counts),
        "same_source": dict(same_source_counts),
        "cross_source": dict(cross_source_counts),
        "changed_pairs": changed_pairs,
        "lookup_errors": lookup_errors,
        "elapsed_seconds": elapsed,
    }

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\n=== Visual uniqueness comparison ===")
    print(f"Candidates:          {len(baseline)}")
    print(f"Candidate pairs:     {total}")
    print(f"Stable distinct:     {counts['stable_distinct']}")
    print(f"Stable duplicate:    {counts['stable_duplicate']}")
    print(f"Newly detected:      {counts['newly_detected']}")
    print(f"No longer detected:  {counts['no_longer_detected']}")
    print(f"Decision agreement:  {agreement:.2%}")
    print(f"Index lookup errors: {len(lookup_errors)}")

    print("\nSame-source comparisons:")

    for name, count in sorted(same_source_counts.items()):
        print(f"  {name}: {count}")

    print("\nCross-source comparisons:")

    for name, count in sorted(cross_source_counts.items()):
        print(f"  {name}: {count}")

    print("\nChanged decisions:")

    for pair in changed_pairs:
        first = pair["first"]
        second = pair["second"]

        print(f"\n  {pair['classification']}")
        print(
            f"    {first['source']} "
            f"[{first['start']:.3f}-{first['end']:.3f}]"
        )
        print(
            f"    {second['source']} "
            f"[{second['start']:.3f}-{second['end']:.3f}]"
        )

    print(f"\nElapsed: {elapsed:.3f}s")
    print(f"Report:  {args.output}")

    if lookup_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()