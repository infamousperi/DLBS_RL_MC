import re
from pathlib import Path


def rename_rl_screenshots_continuous(
    rgb_folder: str | Path, mask_folder: str | Path
) -> None:
    """Rename new screenshots chronologically to match the RL_RGB_x / RL_MASK_x format."""
    rgb_path = Path(rgb_folder)
    mask_path = Path(mask_folder)
    valid_extensions = [".jpg", ".jpeg", ".png"]

    # 1. Find the highest existing index in the folders
    max_index = 0

    def extract_number(filename, prefix):
        match = re.match(rf"^{prefix}(\d+)", filename.name)
        return int(match.group(1)) if match else 0

    if rgb_path.exists():
        for f in rgb_path.iterdir():
            if f.suffix.lower() in valid_extensions and f.name.startswith("RL_RGB_"):
                max_index = max(max_index, extract_number(f, "RL_RGB_"))

    if mask_path.exists():
        for f in mask_path.iterdir():
            if f.suffix.lower() in valid_extensions and f.name.startswith("RL_MASK_"):
                max_index = max(max_index, extract_number(f, "RL_MASK_"))

    # 2. Grab only the NEW (unrenamed) files and sort them chronologically
    new_rgb_files = sorted(
        [
            f
            for f in rgb_path.iterdir()
            if f.suffix.lower() in valid_extensions and not f.name.startswith("RL_RGB_")
        ]
    )

    new_mask_files = sorted(
        [
            f
            for f in mask_path.iterdir()
            if f.suffix.lower() in valid_extensions
            and not f.name.startswith("RL_MASK_")
        ]
    )

    if not new_rgb_files and not new_mask_files:
        print("No new screenshots found to rename.")
        return

    if len(new_rgb_files) != len(new_mask_files):
        print(
            f"Warning: File count mismatch! RGB has {len(new_rgb_files)}, Mask has {len(new_mask_files)}."
        )
        print("Only renaming up to the matching number of new files.")

    total_new = min(len(new_rgb_files), len(new_mask_files))
    start_index = max_index + 1

    # 3. Iterate and rename the newly added files
    for i in range(total_new):
        seq_num = start_index + i

        new_rgb_name = f"RL_RGB_{seq_num}{new_rgb_files[i].suffix.lower()}"
        new_mask_name = f"RL_MASK_{seq_num}{new_mask_files[i].suffix.lower()}"

        new_rgb_files[i].rename(rgb_path / new_rgb_name)
        new_mask_files[i].rename(mask_path / new_mask_name)

    print(
        f"Successfully renamed {total_new} new file pairs (Started at index {start_index})."
    )
