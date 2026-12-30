"""Reconcile the original provenance flags against the resolved Parquet tables."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    out = args.directory / "resolution_reconciliation.json"
    if out.exists():
        raise FileExistsError(out)
    counts, origins = Counter(), Counter()
    for file, verified in (("master_manifest.parquet", True), ("quarantine_provenance.parquet", False)):
        for batch in pq.ParquetFile(args.directory / file).iter_batches(
                columns=["source_dataset", "previous_label_status", "origin_group", "origin_group_evidence"]):
            for row in batch.to_pylist():
                source, status = row["source_dataset"], row["previous_label_status"]
                counts[(source, status, verified)] += 1
                if verified:
                    origin_source = (row["origin_group"] or "").split(":", 1)[0]
                    origins[(source, origin_source, row["origin_group_evidence"])] += 1
    def records(counter, fields):
        return [dict(zip(fields, key), count=n) for key, n in sorted(counter.items())]
    provisional = [(key, n) for key, n in counts.items() if key[1].startswith("provisional")]
    report = {"original_provisional_rows": sum(n for _, n in provisional),
              "original_provisional_resolved": sum(n for (_, _, verified), n in provisional if verified),
              "original_provisional_quarantined": sum(n for (_, _, verified), n in provisional if not verified),
              "previously_nonprovisional_now_quarantined": sum(n for (_, status, verified), n in counts.items()
                                                                 if not status.startswith("provisional") and not verified),
              "by_source_previous_status_and_verified": records(counts, ("source", "previous_status", "verified")),
              "verified_origin_evidence": records(origins, ("source", "origin_source", "evidence"))}
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if isinstance(v, int)}, indent=2))


if __name__ == "__main__":
    main()
