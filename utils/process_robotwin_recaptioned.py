import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import h5py
import numpy as np


CAMERA_MAP = {
    "cam_high": "head_camera",
    "cam_left_wrist": "left_camera",
    "cam_right_wrist": "right_camera",
}


def _episode_id(path):
    match = re.search(r"(episode\d+)", Path(path).stem)
    if not match:
        raise ValueError(f"Cannot parse episode id from {path}")
    return match.group(1)


def _encode_image(image):
    ok, encoded_image = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("cv2.imencode failed")
    return encoded_image.tobytes()


def _encode_images(images):
    encoded = []
    max_len = 1
    for image in images:
        payload = _encode_image(image)
        encoded.append(payload)
        max_len = max(max_len, len(payload))
    return [item.ljust(max_len, b"\0") for item in encoded], max_len


def _decode_rgb(payload):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cv2.imdecode failed")
    return cv2.resize(image, (640, 480))


def _encode_camera(camera, num_frames):
    encoded = []
    max_len = 1
    for i in range(num_frames):
        payload = _encode_image(_decode_rgb(camera[i]))
        encoded.append(payload)
        max_len = max(max_len, len(payload))
    return [item.ljust(max_len, b"\0") for item in encoded], max_len


def _load_instruction(variant_dir, episode_name, annotation):
    instruction_path = variant_dir / "instructions" / f"{episode_name}.json"
    if instruction_path.exists():
        with open(instruction_path, "r", encoding="utf-8") as f:
            return json.load(f)

    text = annotation.get("scene_description", "")
    return {"seen": [text] if text else [""]}


def _split_movement(moving_instruction):
    text = moving_instruction or ""
    parts = [part.strip() for part in text.split(".") if part.strip()]
    if len(parts) >= 2:
        return parts[0] + ".", parts[1] + "."
    return text, text


def _annotation_for_frame(frame_annotations, frame_id):
    current = frame_annotations[0]
    for annotation in frame_annotations:
        if int(annotation.get("frame_id", 0)) <= frame_id:
            current = annotation
        else:
            break
    return current


def _build_subtask_json(annotation, num_steps):
    source_annotations = sorted(
        annotation.get("frame_annotations", []),
        key=lambda item: int(item.get("frame_id", 0)),
    )
    if not source_annotations:
        raise ValueError("complete annotation has no frame_annotations")

    scene_description = annotation.get("scene_description", "")
    total_subtasks = source_annotations[0].get("total_subtasks", [])

    subtask_starts = []
    last_index = None
    for item in source_annotations:
        subtask_index = int(item.get("current_subtask_index", 0))
        if subtask_index != last_index:
            subtask_starts.append((int(item.get("frame_id", 0)), subtask_index))
            last_index = subtask_index

    def goal_frame_for(item):
        current_index = int(item.get("current_subtask_index", 0))
        for start_frame, subtask_index in subtask_starts:
            if subtask_index > current_index:
                return max(0, min(start_frame, num_steps - 1))
        return num_steps - 1

    frame_annotations = []
    current = source_annotations[0]
    source_idx = 0
    for frame_id in range(num_steps):
        while (
            source_idx + 1 < len(source_annotations)
            and int(source_annotations[source_idx + 1].get("frame_id", 0)) <= frame_id
        ):
            source_idx += 1
            current = source_annotations[source_idx]

        plan = current.get("remaining_subtasks") or total_subtasks
        if isinstance(plan, str):
            plan = [plan]

        frame_annotations.append({
            "frame_id": frame_id,
            "goal_frame_idx": goal_frame_for(current),
            "plan": plan,
            "subtask": current.get("current_subtask", ""),
            "movement": current.get("moving_instruction", ""),
            "current_subtask_index": current.get("current_subtask_index", 0),
        })

    return {
        "index_type": "frame",
        "annotation_level": "frame",
        "goal_frame_policy": "subtask_change_frame",
        "scene_description": scene_description,
        "frame_annotations": frame_annotations,
    }


def convert_episode(hdf5_path, output_root):
    hdf5_path = Path(hdf5_path)
    episode_name = _episode_id(hdf5_path)
    variant_dir = hdf5_path.parent.parent
    task_dir = variant_dir.parent
    rel_variant_dir = variant_dir.relative_to(task_dir.parent)

    annotation_path = variant_dir / "complete_annotation_data" / f"{episode_name}.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing annotation: {annotation_path}")
    with open(annotation_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    with h5py.File(hdf5_path, "r") as src:
        left_arm = src["joint_action"]["left_arm"][:]
        left_gripper = src["joint_action"]["left_gripper"][:]
        right_arm = src["joint_action"]["right_arm"][:]
        right_gripper = src["joint_action"]["right_gripper"][:]
        states = np.concatenate(
            [left_arm, left_gripper[:, None], right_arm, right_gripper[:, None]],
            axis=1,
        ).astype(np.float32)

        if states.shape[0] < 2:
            raise ValueError(f"Episode too short: {hdf5_path}")

        qpos = states[:-1]
        actions = states[1:]
        left_arm_dim = np.full((qpos.shape[0],), left_arm.shape[1], dtype=np.int64)
        right_arm_dim = np.full((qpos.shape[0],), right_arm.shape[1], dtype=np.int64)

        encoded_images = {}
        for out_name, in_name in CAMERA_MAP.items():
            camera = src["observation"][in_name]["rgb"]
            encoded_images[out_name] = _encode_camera(camera, qpos.shape[0])

    frame_annotations = sorted(
        annotation.get("frame_annotations", []),
        key=lambda item: int(item.get("frame_id", 0)),
    )
    left_text, right_text = [], []
    for frame_id in range(qpos.shape[0]):
        item = _annotation_for_frame(frame_annotations, frame_id)
        left, right = _split_movement(item.get("moving_instruction", ""))
        left_text.append(left.encode("utf-8"))
        right_text.append(right.encode("utf-8"))

    episode_index = int(re.search(r"\d+", episode_name).group(0))
    output_dir = Path(output_root) / rel_variant_dir / f"episode_{episode_index}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_hdf5 = output_dir / f"episode_{episode_index}.hdf5"

    with h5py.File(output_hdf5, "w") as dst:
        dst.create_dataset("action", data=actions)
        obs = dst.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("left_arm_dim", data=left_arm_dim)
        obs.create_dataset("right_arm_dim", data=right_arm_dim)

        image_group = obs.create_group("images")
        for name, (encoded, max_len) in encoded_images.items():
            image_group.create_dataset(name, data=encoded, dtype=f"S{max_len}")

        primitives = dst.create_group("Primitives")
        left_group = primitives.create_group("left")
        right_group = primitives.create_group("right")
        left_group.create_dataset("text", data=left_text, dtype=h5py.string_dtype("utf-8"))
        right_group.create_dataset("text", data=right_text, dtype=h5py.string_dtype("utf-8"))

    instruction = _load_instruction(variant_dir, episode_name, annotation)
    with open(output_dir / f"episode_{episode_index}.json", "w", encoding="utf-8") as f:
        json.dump(instruction, f, ensure_ascii=False, indent=2)

    subtask = _build_subtask_json(annotation, qpos.shape[0])
    with open(output_dir / f"episode_{episode_index}_subtask.json", "w", encoding="utf-8") as f:
        json.dump(subtask, f, ensure_ascii=False, indent=2)

    return output_hdf5


def iter_hdf5_files(input_root):
    yield from sorted(Path(input_root).rglob("data/episode*.hdf5"))



def _valid_output_hdf5(path):
    try:
        with h5py.File(path, "r") as f:
            qpos_len = f["observations"]["qpos"].shape[0]
            action_len = f["action"].shape[0]
            for camera_name in CAMERA_MAP:
                if f["observations"]["images"][camera_name].shape[0] != qpos_len:
                    return False
            return qpos_len > 0 and action_len > 0
    except Exception:
        return False

def _convert_one(task):
    hdf5_path, input_root, output_root, overwrite = task
    hdf5_path = Path(hdf5_path)
    try:
        episode_name = _episode_id(hdf5_path)
        episode_index = int(re.search(r"\d+", episode_name).group(0))
        variant_dir = hdf5_path.parent.parent
        rel_variant_dir = variant_dir.relative_to(Path(input_root))
        output_hdf5 = Path(output_root) / rel_variant_dir / f"episode_{episode_index}" / f"episode_{episode_index}.hdf5"
        if output_hdf5.exists() and not overwrite and _valid_output_hdf5(output_hdf5):
            return "skipped", str(hdf5_path), None
        convert_episode(hdf5_path, output_root)
        return "converted", str(hdf5_path), None
    except Exception as exc:
        return "error", str(hdf5_path), str(exc)


def main():
    parser = argparse.ArgumentParser(description="Convert RoboTwin_Recaptioned data to HALO RoboTwin format.")
    parser.add_argument(
        "--input-root",
        default="/root/workspace/shouqx@xiaopeng.com/dataset/Robotwin_Recaptioned/RoboTwin2.0",
    )
    parser.add_argument(
        "--output-root",
        default="/root/workspace/shouqx@xiaopeng.com/dataset/Robotwin_Recaptioned/RoboTwin2.0_HALO",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    files = list(iter_hdf5_files(args.input_root))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No episode HDF5 files found under {args.input_root}")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    converted = skipped = errors = 0
    tasks = [(str(path), args.input_root, args.output_root, args.overwrite) for path in files]
    if args.workers <= 1:
        for idx, (status, path, error) in enumerate((_convert_one(task) for task in tasks), start=1):
            if status == "converted":
                converted += 1
                print(f"[{idx}/{len(files)}] converted {path}", flush=True)
            elif status == "skipped":
                skipped += 1
            else:
                errors += 1
                print(f"[ERROR] {path}: {error}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_convert_one, task) for task in tasks]
            for idx, future in enumerate(as_completed(futures), start=1):
                status, path, error = future.result()
                if status == "converted":
                    converted += 1
                    print(f"[{idx}/{len(files)}] converted {path}", flush=True)
                elif status == "skipped":
                    skipped += 1
                else:
                    errors += 1
                    print(f"[ERROR] {path}: {error}", flush=True)

    print(f"Done. converted={converted}, skipped={skipped}, errors={errors}, output_root={output_root}", flush=True)


if __name__ == "__main__":
    main()
