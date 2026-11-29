"""Exercise rigid, mutable and scene-replacement cases with the deployed reader."""
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import sys

import numpy as np


def test_reader(module):
    meta = {"bottle": {"geometry": {"oriented_bbox": {"vertices": [[1, 2, 3]]}}}}
    layout = SimpleNamespace(
        instance_type_by_env=[{"bottle": "Rigid", "cloth": "Deformable", "bin": "Geometry"}],
        object_records_by_type={"Rigid": SimpleNamespace(metadata_by_env=[meta]),
                                "Geometry": SimpleNamespace(metadata_by_env=[{}])},
    )
    calls = []
    def native(inst_name, env_idx):
        calls.append((inst_name, env_idx))
        return len(calls)
    layout.get_instance_bbox_vertices = native
    reader = module.static_box_reader(layout)
    assert np.array_equal(reader("bottle", 0), [[1, 2, 3]])
    assert reader("bottle", 0) is reader("bottle", 0)
    assert [reader("cloth", 0), reader("cloth", 0), reader("bin", 0)] == [1, 2, 3]
    meta["bottle"]["geometry"]["oriented_bbox"]["vertices"] = [[3, 2, 1]]
    assert np.array_equal(module.static_box_reader(layout)("bottle", 0), [[3, 2, 1]])
    assert len(calls) == 3


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("bottle_geometry", Path(sys.argv[1]))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    test_reader(module)
    print("passed rigid shape, dynamic fallback, missing metadata, and reset")
