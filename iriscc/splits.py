"""Train/validation/test split of a sample folder, shared by the data loader and the statistics.

Samples are ordered by file name (``sample_YYYYMMDD.npz`` carries the date), so the order never
depends on where a symbolic link points. Each split starts at its start date and ends the day
before the next split starts: no sample is dropped between two splits.
"""

from pathlib import Path


def sorted_sample_files(sample_dir) -> list[Path]:
    """Sample files of a dataset folder, ordered by file name. Links are not resolved."""
    return sorted(Path(sample_dir).glob("sample*"), key=lambda path: path.name)


def resolve_split_index(dataset, dataset_dir, date_token: str, split_name: str) -> int:
    """Index of ``sample_<date_token>.npz`` in ``dataset`` (paths, ordered by file name)."""
    names = [Path(str(item)).name for item in dataset]
    expected = f"sample_{date_token}.npz"
    if expected in names:
        return names.index(expected)

    if not names:
        msg = f"Dataset directory '{dataset_dir}' contains no sample_*.npz files."
        raise ValueError(msg)

    first = Path(names[0]).stem.removeprefix("sample_")
    last = Path(names[-1]).stem.removeprefix("sample_")
    msg = f"Could not resolve {split_name} split '{date_token}' in '{dataset_dir}'. Available sample range is {first}..{last}."
    raise ValueError(msg)


def validate_split_order(train_start: int, val_start: int, test_start: int) -> None:
    if not (train_start < val_start < test_start):
        msg = (
            "Invalid split ordering for statistics computation: "
            f"train_start={train_start}, val_start={val_start}, test_start={test_start}. "
            "Expected train < val < test."
        )
        raise ValueError(msg)


def split_boundaries(dataset, dataset_dir, split_dates) -> tuple[int, int, int]:
    """Start index of the train, validation and test splits in ``dataset``."""
    train_start = resolve_split_index(dataset, dataset_dir, split_dates[0], "train")
    val_start = resolve_split_index(dataset, dataset_dir, split_dates[1], "validation")
    test_start = resolve_split_index(dataset, dataset_dir, split_dates[2], "test")
    validate_split_order(train_start, val_start, test_start)
    return train_start, val_start, test_start


def split_sample_files(sample_dir, split_dates) -> dict[str, list[Path]]:
    """Sample files of each split: train [train, val), val [val, test), test [test, end]."""
    files = sorted_sample_files(sample_dir)
    train_start, val_start, test_start = split_boundaries(files, sample_dir, split_dates)
    return {
        "train": files[train_start:val_start],
        "val": files[val_start:test_start],
        "test": files[test_start:],
    }
