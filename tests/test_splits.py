from pathlib import Path

import pytest

from iriscc.splits import (
    resolve_split_index,
    sorted_sample_files,
    split_boundaries,
    split_sample_files,
    validate_split_order,
)


def make_samples(folder: Path, dates: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for date in dates:
        (folder / f"sample_{date}.npz").write_bytes(b"x")


def days(first: int, last: int) -> list[str]:
    return [f"200301{day:02d}" for day in range(first, last + 1)]


def names(files) -> list[str]:
    return [Path(str(item)).name for item in files]


def test_splits_cover_every_sample_without_gaps(tmp_path):
    make_samples(tmp_path, days(1, 10))

    splits = split_sample_files(tmp_path, ["20030101", "20030105", "20030108"])

    assert names(splits["train"]) == [f"sample_{d}.npz" for d in days(1, 4)]
    assert names(splits["val"]) == [f"sample_{d}.npz" for d in days(5, 7)]
    assert names(splits["test"]) == [f"sample_{d}.npz" for d in days(8, 10)]
    assert sum(len(files) for files in splits.values()) == 10


def test_samples_before_train_start_are_not_used(tmp_path):
    make_samples(tmp_path, days(1, 10))

    splits = split_sample_files(tmp_path, ["20030103", "20030105", "20030108"])

    assert names(splits["train"])[0] == "sample_20030103.npz"
    assert sum(len(files) for files in splits.values()) == 8


def test_order_follows_link_names_not_link_targets(tmp_path):
    targets = tmp_path / "targets"
    links = tmp_path / "links"
    targets.mkdir()
    links.mkdir()
    dates = days(1, 6)
    for rank, date in enumerate(dates):
        target = targets / f"z{len(dates) - rank}_{date}.npz"  # target order is the reverse of the date order
        target.write_bytes(b"x")
        (links / f"sample_{date}.npz").symlink_to(target)

    files = sorted_sample_files(links)
    splits = split_sample_files(links, ["20030101", "20030103", "20030105"])

    assert names(files) == [f"sample_{d}.npz" for d in dates]
    assert names(splits["train"]) == ["sample_20030101.npz", "sample_20030102.npz"]
    assert names(splits["val"]) == ["sample_20030103.npz", "sample_20030104.npz"]
    assert names(splits["test"]) == ["sample_20030105.npz", "sample_20030106.npz"]


def test_loader_and_statistics_style_indices_agree(tmp_path):
    make_samples(tmp_path, days(1, 10))
    files = sorted_sample_files(tmp_path)

    train_start, val_start, test_start = split_boundaries(files, tmp_path, ["20030101", "20030105", "20030108"])
    splits = split_sample_files(tmp_path, ["20030101", "20030105", "20030108"])

    assert (train_start, val_start, test_start) == (0, 4, 7)
    assert len(splits["train"]) == val_start - train_start
    assert len(splits["val"]) == test_start - val_start
    assert len(splits["test"]) == len(files) - test_start


def test_missing_split_date_reports_available_range(tmp_path):
    make_samples(tmp_path, ["20200504", "20241231"])

    with pytest.raises(ValueError, match=r"Available sample range is 20200504\.\.20241231"):
        resolve_split_index(sorted_sample_files(tmp_path), tmp_path, "20030101", "train")


def test_empty_folder_is_reported(tmp_path):
    with pytest.raises(ValueError, match="contains no sample_"):
        split_sample_files(tmp_path, ["20030101", "20030105", "20030108"])


def test_split_order_must_be_increasing(tmp_path):
    make_samples(tmp_path, days(1, 10))

    with pytest.raises(ValueError, match="Expected train < val < test"):
        split_sample_files(tmp_path, ["20030105", "20030101", "20030108"])

    with pytest.raises(ValueError, match="Expected train < val < test"):
        validate_split_order(10, 10, 20)
