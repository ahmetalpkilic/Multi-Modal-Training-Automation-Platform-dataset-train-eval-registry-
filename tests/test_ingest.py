from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session, sessionmaker

from rlrs.datasets.ingest import ingest_dataset
from rlrs.db.models import Base, DatasetVersion, Item, Split
from rlrs.db.session import get_engine


def _make_image(path: Path) -> None:
    image = Image.new("RGB", (4, 4), color=(255, 0, 0))
    image.save(path)


def _make_session() -> Session:
    engine = get_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)()


def test_ingest_dataset_from_folder(tmp_path):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (root / split).mkdir(parents=True)

    _make_image(root / "train" / "a.png")
    _make_image(root / "train" / "b.png")
    _make_image(root / "val" / "c.png")
    _make_image(root / "test" / "d.png")

    (root / "train" / "bad.txt").write_text("not an image")

    session = _make_session()
    version, skipped = ingest_dataset(
        session=session,
        name="demo",
        description="demo dataset",
        folder=root,
        version="v1",
    )

    assert skipped == 1
    assert version.id
    assert version.checksum
    assert version.num_items == 4

    splits = session.query(Split).all()
    items = session.query(Item).all()
    versions = session.query(DatasetVersion).all()

    assert len(versions) == 1
    assert len(splits) == 3
    assert len(items) == 4
    assert all(item.checksum for item in items)
