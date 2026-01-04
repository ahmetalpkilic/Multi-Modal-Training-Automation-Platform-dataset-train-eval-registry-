from sqlalchemy.orm import Session, sessionmaker

from rlrs.db.models import Base
from rlrs.db.repository import (
    add_dataset_version,
    add_item,
    create_dataset,
    create_split,
    get_dataset,
    get_dataset_version,
    list_dataset_versions,
    list_datasets,
)
from rlrs.db.session import get_engine


def _make_session() -> Session:
    engine = get_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)()


def test_crud_repository_roundtrip():
    session = _make_session()
    dataset = create_dataset(session, name="demo", description="demo dataset")

    version = add_dataset_version(
        session,
        dataset_id=dataset.id,
        version="v1",
        source_uri="s3://bucket/data",
        checksum="abc123",
        num_items=2,
    )

    split = create_split(session, dataset_version_id=version.id, name="train")
    item = add_item(session, split_id=split.id, uri="s3://bucket/item1", checksum="sum1")

    fetched_dataset = get_dataset(session, dataset.id)
    fetched_version = get_dataset_version(session, version.id)
    datasets = list_datasets(session)
    versions = list_dataset_versions(session, dataset.id)

    assert fetched_dataset is not None
    assert fetched_dataset.name == "demo"
    assert fetched_version is not None
    assert fetched_version.version == "v1"
    assert item.split_id == split.id
    assert [d.id for d in datasets] == [dataset.id]
    assert [v.id for v in versions] == [version.id]
