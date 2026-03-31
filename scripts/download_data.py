"""
Download PARSEME Shared Task data (editions 1.1, 1.2, and 2.0).

The data is available from the PARSEME GitLab repository:
https://gitlab.com/parseme/sharedtask-data

This script clones the repository and makes all editions available.

Languages with Romanian data:
    PARSEME 1.1 (2018): BG, DE, EL, EN, ES, EU, FA, FR, HE, HI, HR, HU,
                        IT, LT, PL, PT, RO, SL, TR
    PARSEME 1.2 (2020): EU, ZH, FR, DE, HE, HI, GA, IT, EL, PL, PT, RO,
                        SV, TR
    PARSEME 2.0 (2024): DE, EL, EU, FR, GA, HE, HI, IT, PL, PT, RO, SV,
                        TR, ZH (and others)
"""

import os
import sys
import subprocess
import shutil
import argparse


# All PARSEME editions and their language sets
PARSEME_VERSIONS = {
    "1.1": [
        "BG", "DE", "EL", "EN", "ES", "EU", "FA", "FR", "HE", "HI",
        "HR", "HU", "IT", "LT", "PL", "PT", "RO", "SL", "TR",
    ],
    "1.2": [
        "EU", "ZH", "FR", "DE", "HE", "HI", "GA", "IT", "EL", "PL",
        "PT", "RO", "SV", "TR",
    ],
    "2.0": [
        "DE", "EL", "EU", "FR", "GA", "HE", "HI", "IT", "PL", "PT",
        "RO", "SV", "TR", "ZH",
    ],
}


def download_parseme_data(output_dir: str = "data/raw"):
    """
    Download PARSEME shared task data (all editions).

    Args:
        output_dir: Directory to save the data.
    """
    os.makedirs(output_dir, exist_ok=True)

    repo_url = "https://gitlab.com/parseme/sharedtask-data.git"
    clone_dir = os.path.join(output_dir, "sharedtask-data")

    if os.path.exists(clone_dir):
        print(f"Data directory already exists: {clone_dir}")
        print("To re-download, delete this directory first.")
        return clone_dir

    print(f"Downloading PARSEME shared task data...")
    print("This may take a while (~500MB)...")

    # Try git clone first, fall back to tarball download
    clone_success = False
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, clone_dir],
            check=True,
            capture_output=True,
            text=True,
        )
        clone_success = True
        print(f"Data downloaded via git clone to: {clone_dir}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        error_msg = e.stderr if hasattr(e, 'stderr') else str(e)
        print(f"Git clone failed: {error_msg}")
        print("Falling back to tarball download...")

    if not clone_success:
        # Download as tarball (more reliable on restricted networks)
        tarball_url = "https://gitlab.com/parseme/sharedtask-data/-/archive/master/sharedtask-data-master.tar.gz"
        tarball_path = os.path.join(output_dir, "sharedtask-data.tar.gz")
        try:
            subprocess.run(
                ["wget", "-O", tarball_path, tarball_url],
                check=True,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Try curl if wget is not available
            try:
                subprocess.run(
                    ["curl", "-L", "-o", tarball_path, tarball_url],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except (subprocess.CalledProcessError, FileNotFoundError) as e2:
                print(f"Error downloading tarball: {e2}")
                print(f"\nManual download: {tarball_url}")
                print(f"  Extract to {clone_dir}")
                sys.exit(1)

        # Extract tarball
        try:
            os.makedirs(clone_dir, exist_ok=True)
            subprocess.run(
                ["tar", "xzf", tarball_path, "--strip-components=1", "-C", clone_dir],
                check=True,
                capture_output=True,
                text=True,
            )
            os.remove(tarball_path)
            print(f"Data downloaded via tarball to: {clone_dir}")
        except subprocess.CalledProcessError as e:
            print(f"Error extracting tarball: {e.stderr}")
            sys.exit(1)

    # PARSEME 2.0 stores languages under subtask1/
    VERSION_SUBDIR = {"1.1": "", "1.2": "", "2.0": "subtask1"}

    # Verify all editions exist
    for version in ["1.1", "1.2", "2.0"]:
        version_dir = os.path.join(clone_dir, version)
        subdir = VERSION_SUBDIR.get(version, "")
        lang_root = os.path.join(version_dir, subdir) if subdir else version_dir
        if os.path.exists(lang_root):
            print(f"\nPARSEME {version} data found at: {lang_root}")
            languages = [
                d for d in os.listdir(lang_root)
                if os.path.isdir(os.path.join(lang_root, d)) and len(d) == 2
            ]
            print(f"  Languages: {sorted(languages)}")
            # Check Romanian specifically
            ro_dir = os.path.join(lang_root, "RO")
            if os.path.exists(ro_dir):
                files = [f for f in os.listdir(ro_dir) if f.endswith(".cupt")]
                print(f"  RO files: {', '.join(sorted(files))}")
            else:
                print(f"  RO: not available in {version}")
        else:
            print(f"\nWarning: PARSEME {version} directory not found at {lang_root}")

    return clone_dir


def verify_data(data_root: str = "data/raw/sharedtask-data",
                versions: list = None):
    """
    Verify that the PARSEME data is properly downloaded.

    Args:
        data_root: Root path to the PARSEME shared task data.
        versions: List of versions to verify (default: all).
    """
    if versions is None:
        versions = ["1.1", "1.2", "2.0"]

    # PARSEME 2.0 stores languages under subtask1/
    VERSION_SUBDIR = {"1.1": "", "1.2": "", "2.0": "subtask1"}
    required_splits = ["train.cupt", "dev.cupt", "test.cupt"]
    # PARSEME 2.0 uses test.blind.cupt (no gold labels)
    SPLIT_ALIASES = {"test.cupt": ["test.cupt", "test.blind.cupt"]}
    all_ok = True

    for version in versions:
        version_dir = os.path.join(data_root, version)
        subdir = VERSION_SUBDIR.get(version, "")
        lang_root = os.path.join(version_dir, subdir) if subdir else version_dir
        expected_languages = PARSEME_VERSIONS.get(version, [])

        print(f"\nVerifying PARSEME {version} data...")

        if not os.path.exists(lang_root):
            print(f"  Directory not found: {lang_root}")
            all_ok = False
            continue

        for lang in expected_languages:
            lang_dir = os.path.join(lang_root, lang)
            if not os.path.exists(lang_dir):
                if lang == "RO":
                    print(f"  MISSING (required): {lang}")
                    all_ok = False
                else:
                    print(f"  MISSING (optional): {lang}")
                continue

            for split in required_splits:
                # Try canonical name and known aliases
                candidates = SPLIT_ALIASES.get(split, [split])
                found = False
                for candidate in candidates:
                    split_path = os.path.join(lang_dir, candidate)
                    if os.path.exists(split_path):
                        with open(split_path, "r", encoding="utf-8") as f:
                            sents = sum(1 for line in f if line.strip() == "")
                        actual_name = candidate if candidate != split else split
                        print(f"  {version}/{lang}/{actual_name}: {sents} sentences")
                        found = True
                        break
                if not found:
                    if lang == "RO":
                        print(f"  MISSING: {version}/{lang}/{split}")
                        all_ok = False

    if all_ok:
        print("\nAll required data files verified successfully!")
    else:
        print("\nSome required files are missing. Please re-download.")

    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download PARSEME shared task data (editions 1.1, 1.2, 2.0)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/raw",
        help="Output directory for downloaded data",
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Only verify existing data without downloading",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["1.1", "1.2", "2.0"],
        help="PARSEME versions to verify (default: 1.1 1.2 2.0)",
    )
    args = parser.parse_args()

    data_root = os.path.join(args.output_dir, "sharedtask-data")
    if args.verify_only:
        verify_data(data_root, args.versions)
    else:
        download_parseme_data(args.output_dir)
        verify_data(data_root, args.versions)
