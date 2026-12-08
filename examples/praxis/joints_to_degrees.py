# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Copy a LeRobot dataset of a six-joint follower with its arm joints converted to degrees.

The so101 rig of Praxis reads and commands the five arm joints in degrees (`use_degrees=True`).
A follower recorded with `use_degrees=False` stores them in -100..100 units of its calibrated
range instead. For an arm with the factory calibration over a full motor turn (the OMX follower),
that range is 360 degrees, so one unit is 1.8 degrees for every joint, and this script converts
the dataset. The gripper (0..100) is the same in both modes and is left as it is.

    python examples/praxis/joints_to_degrees.py --root /path/to/dataset --out /path/to/dataset_deg

The copy holds the data files and the statistics with the first five values of
`observation.state` and `action` scaled; the videos are copied, or linked with `--link`. Train on
it with `lerobot-train --dataset.repo_id=local/dataset_deg --dataset.root=/path/to/dataset_deg`,
and run the follower with `--robot.use_degrees=true`.

An arm calibrated over the range of each joint (an SO-100 / SO-101, a Koch) has a different scale
and offset per joint, which this script does not know: record those with `use_degrees=True`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__all__ = ["OMX_DEGREES_PER_UNIT", "joints_to_degrees"]

#: Degrees per -100..100 unit for a calibration range of one full turn (360 / 200).
OMX_DEGREES_PER_UNIT = 1.8
ARM_JOINTS = 5
KEYS = ("observation.state", "action")
#: The statistics that scale with the values (`count` does not).
SCALED_STATS = ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")


def _scaled(column: pa.ChunkedArray, scale: float, dtype: type) -> pa.Array:
    rows = np.stack(column.to_numpy(zero_copy_only=False)).astype(np.float64)
    rows[:, :ARM_JOINTS] *= scale
    return pa.array(rows.astype(dtype).tolist(), type=column.type)


def joints_to_degrees(root: Path, out: Path, scale: float = OMX_DEGREES_PER_UNIT, link: bool = False) -> None:
    """Write the dataset at `root` to `out` with the five arm joints multiplied by `scale`."""
    root = root.resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists")
    info = json.loads((root / "meta" / "info.json").read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"expected a v3 dataset, got codebase_version {info.get('codebase_version')!r}")
    for key in KEYS:
        names = info["features"][key].get("names") or []
        if len(names) != ARM_JOINTS + 1 or "gripper" not in str(names[-1]):
            raise ValueError(f"{key}: expected five arm joints and the gripper, got {names}")

    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in KEYS:
            index = table.schema.get_field_index(key)
            table = table.set_column(index, key, _scaled(table[key], scale, np.float32))
        target = out / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)

    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in KEYS:
            for stat in SCALED_STATS:
                name = f"stats/{key}/{stat}"
                if name in table.schema.names:
                    index = table.schema.get_field_index(name)
                    table = table.set_column(index, name, _scaled(table[name], scale, np.float64))
        target = out / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)

    stats = json.loads((root / "meta" / "stats.json").read_text())
    for key in KEYS:
        for stat in SCALED_STATS:
            if stat in stats.get(key, {}):
                values = np.asarray(stats[key][stat], dtype=np.float64)
                values[:ARM_JOINTS] *= scale
                stats[key][stat] = values.tolist()
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=4) + "\n")
    for name in ("info.json", "tasks.parquet"):
        shutil.copy2(root / "meta" / name, out / "meta" / name)
    videos = root / "videos"
    if videos.exists():
        if link:
            (out / "videos").symlink_to(videos, target_is_directory=True)
        else:
            shutil.copytree(videos, out / "videos")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="the dataset directory (data/, meta/, videos/)"
    )
    parser.add_argument("--out", type=Path, required=True, help="the directory of the copy (must not exist)")
    parser.add_argument(
        "--scale",
        type=float,
        default=OMX_DEGREES_PER_UNIT,
        help="degrees per unit of the five arm joints (default: 1.8, a calibration range of one full turn)",
    )
    parser.add_argument("--link", action="store_true", help="link the videos instead of copying them")
    args = parser.parse_args()
    joints_to_degrees(args.root, args.out, scale=args.scale, link=args.link)
    print(f"wrote {args.out}: the arm joints of {', '.join(KEYS)} times {args.scale:g}")


if __name__ == "__main__":
    main()
