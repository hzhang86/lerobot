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
"""Fine-tuning on the so101 rig, on a tiny random model: the joint-space training windows.

The praxis repository publishes no joint-space trainer, so there is no reference to compare the
loss with. The tests pin what defines the targets instead: decoding them as the session decodes a
sampled chunk at inference gives the recorded commands back.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.policies.praxis.praxis_core import so101
from lerobot.policies.praxis.praxis_core.robot_io import contiguous_chunk_geometry
from lerobot.policies.praxis.praxis_core.train.objective import encode_window
from lerobot.utils.constants import ACTION, OBS_STATE

from .tiny_model import SO101_CAMERA_KEYS, SO101_REST, make_tiny_so101_policy, tiny_so101_lerobot_config

pytest.importorskip("transformers", reason="praxis requires the praxis extra (transformers)")

TILE = (3, 96, 128)  # a fixed point of the fit rule: such frames are tiles
RAW = (3, 120, 160)  # the fit rule trims these to 96 x 160
EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "praxis"


def load_example(name: str) -> ModuleType:
    """A script of ``examples/praxis``, imported by path."""
    spec = importlib.util.spec_from_file_location(f"praxis_example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def so101_training_batch(policy, seed: int = 0, batch: int = 1, image: tuple[int, int, int] = TILE) -> dict:
    """A LeRobot training batch of `batch` so101 windows: random cameras, joints moving from the rest pose."""
    frames = policy.config.window_frames
    rng = np.random.default_rng(seed)
    out: dict = {}
    for key in policy.config.image_keys:
        stack = rng.integers(0, 256, size=(batch, frames, *image), dtype=np.uint8)
        out[key] = torch.from_numpy(stack).float() / 255
    t = np.arange(frames, dtype=np.float32)[None, :, None] / frames
    # Degrees for the five joints, `gripper.pos` between the closed (1.4) and the open (42.1) reading.
    drift = np.array([20.0, 30.0, -25.0, 15.0, -10.0, 35.0], dtype=np.float32)
    state = np.array(SO101_REST, dtype=np.float32) + drift * t
    state = state + rng.normal(0, 0.05, size=(batch, frames, 6)).astype(np.float32)
    action = state + np.array([1.5, 2.0, -1.0, 1.0, 0.5, 2.0], dtype=np.float32)
    out[OBS_STATE] = torch.from_numpy(state)
    out[ACTION] = torch.from_numpy(action)
    out["task"] = [f"Put cube {b} in the box." for b in range(batch)]
    return out


@pytest.mark.parametrize("n_views", [1, 2])
def test_training_targets_decode_to_the_recorded_commands(n_views: int) -> None:
    """The targets of a window are the inverse of the inference decode: decoding the tokens of each
    chunk against the observed joints at its start gives the commanded joints of the dataset."""
    policy = make_tiny_so101_policy(seed=1, n_views=n_views, image_shape=TILE)
    batch = so101_training_batch(policy, seed=2, batch=2)
    windows = policy._training_windows(batch)
    assert len(windows) == 2
    chunking = policy.config.model_config["chunking"]
    geometry = contiguous_chunk_geometry(int(chunking["action_chunk"]), int(chunking["n_chunks"]))
    session = policy._new_session()
    assert isinstance(session, so101.So101ServeSession)
    for index, window in enumerate(windows):
        assert (
            window.frames.shape == (93, 3, TILE[1], n_views * TILE[2]) and window.frames.dtype == torch.uint8
        )
        assert window.actions_rel.shape == (93, 6) and window.proprio_abs.shape == (4, 6)
        assert window.prompt == batch["task"][index]
        encoded = encode_window(window, policy.vae, policy._text, policy.config.model_config, "cpu")
        tokens = encoded.actions[0]  # (4 chunks x 6 tokens, 4 rows x 6 values)
        state = batch[OBS_STATE][index].numpy()
        action = batch[ACTION][index].numpy()
        for k, (offset, length) in enumerate(geometry):
            chunk = tokens[6 * k : 6 * (k + 1)][None]
            _rows, rel = session.decode_actions(SimpleNamespace(depth=k), chunk)
            assert len(rel) == length
            anchor = so101.lerobot_to_model(state[offset], session.grip)
            targets = session.rel_to_targets(rel, anchor)
            np.testing.assert_allclose(targets, action[offset : offset + length], atol=2e-3)
        # the proprio of each chunk is the observed state at its start, in model units
        starts = [offset for offset, _ in geometry]
        np.testing.assert_allclose(
            window.proprio_abs, so101.lerobot_to_model(state[starts], session.grip), atol=1e-6
        )


@pytest.mark.parametrize("n_views", [1, 2])
def test_training_inputs_are_the_inputs_of_inference(n_views: int) -> None:
    """For the same frames and joints, a training window's encoded inputs are the ones the session
    prepares at inference: the context latents of each chunk, the anchor and the normalized proprio."""
    policy = make_tiny_so101_policy(seed=13, n_views=n_views, image_shape=TILE, max_context_chunks=3)
    batch = so101_training_batch(policy, seed=14)
    window = policy._training_windows(batch)[0]
    encoded = encode_window(window, policy.vae, policy._text, policy.config.model_config, "cpu")

    prepared = []
    prepare = so101.So101ServeSession.prepare

    def record(self, obs, **kwargs):  # noqa: ANN001, ANN003, ANN202
        prepared.append(prepare(self, obs, **kwargs))
        return prepared[-1]

    policy.reset()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(so101.So101ServeSession, "prepare", record)
        for tick in range(70):  # the chunks start at ticks 0, 21, 45 and 69
            obs = {key: batch[key][:, tick] for key in policy.config.image_keys}
            obs[OBS_STATE] = batch[OBS_STATE][:, tick]
            obs["task"] = batch["task"]
            policy.select_action(obs)
    assert [inputs.depth for inputs in prepared] == [0, 1, 2, 3]
    for inputs in prepared:
        depth = inputs.depth
        assert torch.equal(inputs.anchor.to(encoded.anchor.dtype), encoded.anchor)
        for clean, chunk in zip(inputs.cleans, encoded.chunks[:depth], strict=True):
            assert torch.equal(clean.to(chunk.dtype), chunk)
        assert torch.equal(inputs.proprio_all, encoded.proprio[:, : depth + 1])


@pytest.mark.parametrize("n_views,image", [(1, TILE), (2, TILE), (2, RAW)])
def test_forward_trains_the_so101_rig(n_views: int, image: tuple[int, int, int]) -> None:
    """`forward` gives the objective's loss on joint-space windows, with gradients for the weights."""
    policy = make_tiny_so101_policy(
        seed=3,
        n_views=n_views,
        image_shape=image,
        text_dropout=0.0,
        proprio_dropout=0.0,
        activation_checkpointing=False,
    )
    policy.train()
    batch = so101_training_batch(policy, seed=4, batch=2, image=image)
    loss, metrics = policy.forward(batch)
    assert torch.isfinite(loss) and loss.requires_grad
    assert {"loss_video", "loss_action"} <= set(metrics)
    loss.backward()
    grads = [p.grad for p in policy.model.action_expert.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    assert int(policy.train_counter.calls) == 1
    # the same windows and draws give the same loss
    policy.train_counter.calls.zero_()
    again, _ = policy.forward(batch)
    assert torch.equal(loss.detach(), again.detach())


def test_raw_frames_take_the_fit_rule_and_tiles_pass_through() -> None:
    """Raw camera frames go through the rig's fit rule; frames that are its tiles already are kept."""
    policy = make_tiny_so101_policy(seed=5, n_views=2, image_shape=RAW)
    raw = so101_training_batch(policy, seed=6, image=RAW)
    window = policy._training_windows(raw)[0]
    assert window.frames.shape == (93, 3, 96, 2 * 160)  # each view trimmed to the 32 px grid
    views = [raw[key][0] for key in SO101_CAMERA_KEYS]
    tiles = dict(zip(SO101_CAMERA_KEYS, views, strict=True))
    from lerobot.policies.praxis.processor_praxis import tile_views_so101

    tiled = {**raw, **{key: value[None] for key, value in tile_views_so101(tiles).items()}}
    again = policy._training_windows(tiled)[0]
    assert torch.equal(window.frames, again.frames)


def test_window_stride_reads_a_30_fps_dataset_at_15_hz() -> None:
    policy = make_tiny_so101_policy(seed=7, n_views=1, image_shape=TILE)
    config = policy.config
    assert config.control_hz == 15.0
    assert config.observation_delta_indices == list(range(93)) and config.drop_n_last_frames == 93
    config.window_stride = 2
    assert config.observation_delta_indices == list(range(0, 186, 2))
    assert config.action_delta_indices == config.observation_delta_indices
    assert config.drop_n_last_frames == 186
    batch = so101_training_batch(policy, seed=8)
    # `make_policy` leaves the dataset's metadata on the config: its rate must give the model's.
    config._runtime_dataset_meta = SimpleNamespace(fps=30)
    assert len(policy._training_windows(batch)) == 1
    config.window_stride = 1
    with pytest.raises(ValueError, match="--policy.window_stride=2"):
        policy._training_windows(batch)
    config._runtime_dataset_meta = SimpleNamespace(fps=20)
    with pytest.raises(ValueError, match="resample the dataset"):
        policy._training_windows(batch)
    config._runtime_dataset_meta = SimpleNamespace(fps=15)
    assert len(policy._training_windows(batch)) == 1
    with pytest.raises(ValueError, match="window_stride must be >= 1"):
        tiny_so101_lerobot_config(n_views=1, window_stride=0)


def test_so101_training_refusals() -> None:
    policy = make_tiny_so101_policy(seed=9, n_views=1, image_shape=TILE)
    batch = so101_training_batch(policy, seed=10)
    ticks = dict(batch)
    ticks[OBS_STATE] = torch.full_like(batch[OBS_STATE], 2048.0)  # raw motor ticks, not degrees
    with pytest.raises(ValueError, match="use_degrees=True"):
        policy._training_windows(ticks)
    seven = dict(batch)
    seven[ACTION] = torch.zeros(1, 93, 7)
    with pytest.raises(ValueError, match="6 joints"):
        policy._training_windows(seven)
    short = dict(batch)
    short[OBS_STATE] = batch[OBS_STATE][:, :50]
    with pytest.raises(ValueError, match="training window"):
        policy._training_windows(short)
    padded = dict(batch)
    padded[f"{ACTION}_is_pad"] = torch.zeros(1, 93, dtype=torch.bool)
    padded[f"{ACTION}_is_pad"][0, -1] = True
    with pytest.raises(ValueError, match="drop_n_last_frames"):
        policy._training_windows(padded)
    with pytest.raises(ValueError, match="'task' string"):
        policy._training_windows({k: v for k, v in batch.items() if k != "task"})


def test_lora_trains_the_so101_action_expert(tmp_path: Path) -> None:
    """The default PEFT targets (the action expert's projections) apply to the so101 rig as they are."""
    pytest.importorskip("peft")
    policy = make_tiny_so101_policy(
        seed=11,
        n_views=2,
        image_shape=TILE,
        text_dropout=0.0,
        proprio_dropout=0.0,
        activation_checkpointing=False,
    )
    policy.config.pretrained_path = tmp_path  # PEFT training needs a checkpoint to start from
    peft_model = policy.wrap_with_peft(peft_cli_overrides={"r": 4, "lora_alpha": 8})
    trainable = [name for name, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    peft_model.train()
    loss, _ = peft_model(so101_training_batch(policy, seed=12))
    loss.backward()
    grads = [p.grad for name, p in peft_model.named_parameters() if p.requires_grad]
    assert all(g is not None for g in grads)


def _unit_dataset(root: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """A minimal v3 dataset directory of a six-joint follower in -100..100 units: 12 frames, one video."""
    rng = np.random.default_rng(0)
    state = rng.uniform(-60, 60, size=(12, 6)).astype(np.float32)
    action = state + rng.uniform(-2, 2, size=(12, 6)).astype(np.float32)
    rows = pa.list_(pa.float32())
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": pa.array(action.tolist(), type=rows),
                "observation.state": pa.array(state.tolist(), type=rows),
                "index": pa.array(np.arange(12), type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    stats = {
        key: {
            "min": values.min(0).astype(np.float64).tolist(),
            "max": values.max(0).astype(np.float64).tolist(),
            "count": [12],
        }
        for key, values in ((OBS_STATE, state), (ACTION, action))
    }
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {"codebase_version": "v3.0", "features": {key: {"names": names} for key in (OBS_STATE, ACTION)}}
        )
    )
    pq.write_table(pa.table({"task_index": [0]}), root / "meta" / "tasks.parquet")
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], type=pa.int64()),
                "stats/action/max": pa.array([stats[ACTION]["max"]], type=pa.list_(pa.float64())),
                "stats/action/count": pa.array([[12]], type=pa.list_(pa.int64())),
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    video = root / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"not a video")
    return state, action


@pytest.mark.parametrize("link", [False, True])
def test_joints_to_degrees_scales_the_arm_and_keeps_the_gripper(tmp_path: Path, link: bool) -> None:
    """`examples/praxis/joints_to_degrees.py`: the five arm joints of the rows and of the statistics
    times 1.8 (a full-turn calibration range), the gripper, the counts and the videos as they are."""
    example = load_example("joints_to_degrees")
    names = [f"{joint}.pos" for joint in so101.JOINT_NAMES]
    root, out = tmp_path / "units", tmp_path / "degrees"
    state, action = _unit_dataset(root, names)
    example.joints_to_degrees(root, out, link=link)

    table = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet")
    assert table.schema.equals(pq.read_schema(root / "data" / "chunk-000" / "file-000.parquet"))
    for key, source in ((OBS_STATE, state), (ACTION, action)):
        rows = np.stack(table[key].to_numpy(zero_copy_only=False))
        assert rows.dtype == np.float32
        np.testing.assert_allclose(rows[:, :5], source[:, :5] * 1.8, rtol=1e-6)
        np.testing.assert_array_equal(rows[:, 5], source[:, 5])
    assert table["index"].to_pylist() == list(range(12))
    stats = json.loads((out / "meta" / "stats.json").read_text())
    np.testing.assert_allclose(
        stats[ACTION]["max"][:5], action.max(0)[:5].astype(np.float64) * 1.8, rtol=1e-6
    )
    assert stats[ACTION]["max"][5] == pytest.approx(float(action.max(0)[5]))
    assert stats[ACTION]["count"] == [12]
    episodes = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    np.testing.assert_allclose(episodes["stats/action/max"].to_pylist()[0], stats[ACTION]["max"], rtol=1e-12)
    assert episodes["stats/action/count"].to_pylist() == [[12]]
    video = out / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    assert video.read_bytes() == b"not a video" and (out / "videos").is_symlink() is link

    with pytest.raises(FileExistsError):
        example.joints_to_degrees(root, out)
    other = tmp_path / "pose"
    _unit_dataset(other, ["x", "y", "z", "roll", "pitch", "yaw"])
    with pytest.raises(ValueError, match="five arm joints and the gripper"):
        example.joints_to_degrees(other, tmp_path / "pose_degrees")
