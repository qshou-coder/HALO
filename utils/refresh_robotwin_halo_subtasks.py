import argparse
import json
import re
from pathlib import Path

import h5py

from process_robotwin_recaptioned import _build_subtask_json, _episode_id


def iter_input_episodes(input_root):
    yield from sorted(Path(input_root).rglob("data/episode*.hdf5"))


def refresh_episode(hdf5_path, input_root, output_root):
    hdf5_path = Path(hdf5_path)
    input_root = Path(input_root)
    output_root = Path(output_root)

    episode_name = _episode_id(hdf5_path)
    episode_index = int(re.search(r"\d+", episode_name).group(0))
    variant_dir = hdf5_path.parent.parent
    rel_variant_dir = variant_dir.relative_to(input_root)

    annotation_path = variant_dir / "complete_annotation_data" / f"{episode_name}.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing annotation: {annotation_path}")
    with open(annotation_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    output_dir = output_root / rel_variant_dir / f"episode_{episode_index}"
    output_hdf5 = output_dir / f"episode_{episode_index}.hdf5"
    if output_hdf5.exists():
        with h5py.File(output_hdf5, "r") as f:
            num_steps = int(f["observations"]["qpos"].shape[0])
    else:
        with h5py.File(hdf5_path, "r") as f:
            num_steps = int(f["joint_action"]["left_arm"].shape[0]) - 1
        output_dir.mkdir(parents=True, exist_ok=True)

    subtask = _build_subtask_json(annotation, num_steps)
    output_path = output_dir / f"episode_{episode_index}_subtask.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(subtask, f, ensure_ascii=False, indent=2)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Refresh RoboTwin HALO subtask JSON from complete_annotation_data using frame ids.")
    parser.add_argument("--input-root", default="dataset/Robotwin_Recaptioned/RoboTwin2.0")
    parser.add_argument("--output-root", default="dataset/Robotwin_Recaptioned/RoboTwin2.0_HALO")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    files = list(iter_input_episodes(args.input_root))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No episode HDF5 files found under {args.input_root}")

    refreshed = 0
    errors = 0
    for idx, path in enumerate(files, start=1):
        try:
            output_path = refresh_episode(path, args.input_root, args.output_root)
            refreshed += 1
            if idx == 1 or idx % 100 == 0 or idx == len(files):
                print(f"[{idx}/{len(files)}] refreshed {output_path}")
        except Exception as exc:
            errors += 1
            print(f"[ERROR] {path}: {exc}")

    print(f"Done. refreshed={refreshed}, errors={errors}, output_root={args.output_root}")


if __name__ == "__main__":
    main()
