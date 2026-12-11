# AI-generated implementation.
"""Small, immutable CSV dataset versions. Pixels never live in these manifests."""
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ("train", "validation", "test", "excluded")
FIELDS = ("object_id", "source_id", "category", "split", "views", "notes")


def utc_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in (".", ".."):
        raise ValueError(f"Unsafe identifier: {value!r}")
    return value


def validate(rows, loader="gobjaverse"):
    seen = set()
    sources = set()
    if not rows:
        raise ValueError("Dataset cannot be empty")
    for row in rows:
        safe_id(row["object_id"])
        if row["object_id"] in seen or row["source_id"] in sources:
            raise ValueError("Duplicate object/asset: all views must share one split")
        seen.add(row["object_id"])
        sources.add(row["source_id"])
        if row["split"] not in SPLITS:
            raise ValueError(f"Unknown split: {row['split']}")
        parts = row["source_id"].split("/")
        if loader == "gobjaverse":
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                raise ValueError("Expected G-Objaverse source ID dictionary/instance")
        elif len(parts) != 2 or parts[0] != loader or not parts[1]:
            raise ValueError(f"Expected {loader}/<id> source ID")
        views = row["views"].split(";")
        if not views or any(not v.isdigit() or not 0 <= int(v) < 40 for v in views) or len(views) != len({int(v) for v in views}):
            raise ValueError("Views must be unique IDs in [0, 39]")


def assign_splits(rows, seed=42, overfit=False):
    rows = [dict(r) for r in rows]
    included = sorted((r for r in rows if r["split"] != "excluded"), key=lambda r: r["object_id"])
    random.Random(seed).shuffle(included)
    n = len(included)
    if not overfit and n < 10:
        raise ValueError("Use at least 10 included objects for a 70/10/20 split")
    train_end, val_end = int(.7 * n), int(.7 * n) + int(.1 * n)
    for i, row in enumerate(included):
        row["split"] = "train" if overfit or i < train_end else "validation" if i < val_end else "test"
    return rows


def save_version(root, name, rows, *, parent=None, seed=42, purpose="heldout", metadata=None):
    safe_id(name)
    rows = [{k: str(row.get(k, "")) for k in FIELDS} for row in rows]
    validate(rows, (metadata or {}).get("loader", "gobjaverse"))
    if purpose not in ("overfit", "pilot", "heldout"):
        raise ValueError("Purpose must be overfit, pilot, or heldout")
    if purpose == "overfit" and any(r["split"] in ("validation", "test") for r in rows):
        raise ValueError("Overfit versions contain only train/excluded. Choose pilot or heldout for validation/test splits.")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["object_id"]))
    raw = buf.getvalue().encode()
    info = {"schema": 1, "name": name, "parent": parent, "seed": seed, "purpose": purpose,
            "created_at": utc_id(), "csv_sha256": digest(raw), "metadata": metadata or {}}
    # Semantic hash includes pairing/sketch settings and purpose, not just split membership.
    info["version_hash"] = digest(json.dumps({k: v for k, v in info.items() if k not in ("created_at", "name")}, sort_keys=True).encode())
    dest = Path(root) / name
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "objects.csv").write_bytes(raw)
    (dest / "version.json").write_text(json.dumps(info, indent=2))
    return dest


def load_version(path):
    path = Path(path)
    info = json.loads((path / "version.json").read_text())
    raw = (path / "objects.csv").read_bytes()
    if digest(raw) != info["csv_sha256"]:
        raise ValueError("Dataset CSV changed after freezing. Save a NEW version instead.")
    expected = digest(json.dumps({k: v for k, v in info.items() if k not in ("created_at", "name", "version_hash")}, sort_keys=True).encode())
    if expected != info["version_hash"]:
        raise ValueError("Dataset version metadata was modified")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    validate(rows, info.get("metadata", {}).get("loader", "gobjaverse"))
    return rows, info


def statistics(rows):
    counts = Counter(r["split"] for r in rows)
    cats = Counter(c for r in rows if r["split"] != "excluded" for c in (r["category"].split(";") if r["category"] else ["unknown"]))
    return {"objects": len(rows), "splits": dict(counts), "categories_included": dict(cats),
            "unknown_category_objects": sum(not r["category"] for r in rows),
            "views_included": sum(len(r["views"].split(";")) for r in rows if r["split"] != "excluded"),
            "note": "Categories may overlap. No human demographic labels are inferred."}
