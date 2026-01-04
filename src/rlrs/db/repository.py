"""CRUD helpers for dataset registry."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from rlrs.db.models import Dataset, DatasetVersion, Item, Split


def create_dataset(session: Session, name: str, description: str) -> Dataset:
    dataset = Dataset(name=name, description=description)
    session.add(dataset)
    session.commit()
    session.refresh(dataset)
    return dataset


def add_dataset_version(
    session: Session,
    dataset_id: str,
    version: str,
    source_uri: str,
    checksum: str,
    num_items: int,
    coco_annotations_uri: str | None = None,
) -> DatasetVersion:
    dataset_version = DatasetVersion(
        dataset_id=dataset_id,
        version=version,
        source_uri=source_uri,
        coco_annotations_uri=coco_annotations_uri,
        checksum=checksum,
        num_items=num_items,
    )
    session.add(dataset_version)
    session.commit()
    session.refresh(dataset_version)
    return dataset_version


def create_split(session: Session, dataset_version_id: str, name: str) -> Split:
    split = Split(dataset_version_id=dataset_version_id, name=name)
    session.add(split)
    session.commit()
    session.refresh(split)
    return split


def add_item(session: Session, split_id: str, uri: str, checksum: str) -> Item:
    item = Item(split_id=split_id, uri=uri, checksum=checksum)
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


def list_datasets(session: Session) -> list[Dataset]:
    return list(session.scalars(select(Dataset).order_by(Dataset.created_at)))


def get_dataset(session: Session, dataset_id: str) -> Dataset | None:
    return session.get(Dataset, dataset_id)


def get_dataset_by_name(session: Session, name: str) -> Dataset | None:
    return session.scalar(select(Dataset).where(Dataset.name == name))


def list_dataset_versions(session: Session, dataset_id: str) -> list[DatasetVersion]:
    return list(
        session.scalars(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.created_at)
        )
    )


def get_dataset_version(session: Session, version_id: str) -> DatasetVersion | None:
    return session.get(DatasetVersion, version_id)
