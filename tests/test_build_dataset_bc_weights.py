import ast
from pathlib import Path


def test_all_bc_regridding_calls_reuse_weights():
    script = Path(__file__).resolve().parents[1] / "bin/preprocessing/build_dataset_bc.py"
    tree = ast.parse(script.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "interpolation_target_grid"
    ]

    assert calls
    missing = [
        call.lineno
        for call in calls
        if not any(
            keyword.arg == "reuse_weights"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in call.keywords
        )
    ]
    assert not missing, f"BC regridding calls without weight reuse at lines {missing}"
