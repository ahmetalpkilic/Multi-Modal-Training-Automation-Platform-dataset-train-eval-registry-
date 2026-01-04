"""Dataset ingestion helpers."""

from __future__ import annotations

import hashlib
import warnings
from datetime import datetime
from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session

from rlrs.db.models import Dataset, DatasetVersion, Item, Split
from rlrs.db.repository import get_dataset_by_name


def _sha256_bytes(data: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(data)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def _default_version() -> str:
    return datetime.utcnow().strftime("v%Y%m%d%H%M%S")


def get_or_create_dataset(session: Session, name: str, description: str) -> Dataset:
    dataset = get_dataset_by_name(session, name)
    if dataset is None:
        dataset = Dataset(name=name, description=description)
        session.add(dataset)
        session.flush()
    return dataset


def ingest_dataset(
    session: Session,
    name: str,
    description: str,
    folder: str | Path,
    version: str | None = None,
    coco_annotations_uri: str | None = None,
) -> tuple[DatasetVersion, int]:
    root = Path(folder).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    dataset = get_or_create_dataset(session, name=name, description=description)
    version_value = version or _default_version()

    manifest_lines: list[str] = []
    items_by_split: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
    skipped = 0

    for split_name in items_by_split:
        split_dir = root / split_name
        if not split_dir.is_dir():
            warnings.warn(f"Missing split folder: {split_dir}", stacklevel=2)
            continue
        for path in sorted(p for p in split_dir.rglob("*") if p.is_file()):
            if not _verify_image(path):
                warnings.warn(f"Skipping unreadable image: {path}", stacklevel=2)
                skipped += 1
                continue
            checksum = _sha256_file(path)
            rel_path = path.relative_to(root).as_posix()
            manifest_lines.append(f"{rel_path}\t{checksum}")
            items_by_split[split_name].append((path, checksum))

    manifest_lines.sort()
    manifest_blob = "\n".join(manifest_lines).encode("utf-8")
    manifest_checksum = _sha256_bytes(manifest_blob)
    num_items = sum(len(items) for items in items_by_split.values())

    dataset_version = DatasetVersion(
        dataset_id=dataset.id,
        version=version_value,
        source_uri=str(root),
        coco_annotations_uri=coco_annotations_uri,
        checksum=manifest_checksum,
        num_items=num_items,
    )
    session.add(dataset_version)
    session.flush()

    for split_name, items in items_by_split.items():
        split = Split(dataset_version_id=dataset_version.id, name=split_name)
        session.add(split)
        session.flush()
        for path, checksum in items:
            item = Item(split_id=split.id, uri=str(path), checksum=checksum)
            session.add(item)

    session.commit()
    session.refresh(dataset_version)
    return dataset_version, skipped
