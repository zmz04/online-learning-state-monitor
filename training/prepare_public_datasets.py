import json
import ssl
import time
import urllib.request
import zipfile
from pathlib import Path


SOURCES = {
    "FER_2013": {
        "status": "auto_downloaded_by_existing_script",
        "homepage": "https://huggingface.co/datasets/abhilash88/fer2013-enhanced",
        "local_dir": "datasets/FER_2013",
        "note": "Used for facial expression classification.",
    },
    "MPII_Human_Pose": {
        "status": "annotation_auto_download_available",
        "homepage": "http://human-pose.mpi-inf.mpg.de/",
        "annotation_url": "https://datasets.d2.mpi-inf.mpg.de/andriluka14cvpr/mpii_human_pose_v1_u12_2.zip",
        "image_url": "https://datasets.d2.mpi-inf.mpg.de/andriluka14cvpr/mpii_human_pose_v1.tar.gz",
        "local_dir": "datasets/MPII_Human_Pose",
        "note": "The image tarball is very large. This script downloads annotations only by default.",
    },
    "TED_LIUM_3": {
        "status": "manual_large_download",
        "homepage": "https://www.openslr.org/51/",
        "download_url": "https://www.openslr.org/resources/51/TEDLIUM_release-3.tgz",
        "local_dir": "datasets/TED_LIUM_3",
        "note": "Large speech corpus. Download manually or with a dedicated long-running job.",
    },
    "KDD_Cup_2010": {
        "status": "manual_account_required",
        "homepage": "https://pslcdatashop.web.cmu.edu/KDDCup/downloads.jsp",
        "local_dir": "datasets/KDD_Cup_2010",
        "note": "Official educational behavior data usually requires DataShop login/terms.",
    },
}


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return {"path": str(dest), "downloaded": False, "size": dest.stat().st_size}
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception:
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=context) as response:
            dest.write_bytes(response.read())
    return {"path": str(dest), "downloaded": True, "size": dest.stat().st_size}


def count_files(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def main():
    Path("datasets").mkdir(exist_ok=True)
    Path("downloads").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    for source in SOURCES.values():
        Path(source["local_dir"]).mkdir(parents=True, exist_ok=True)

    mpii_zip = download(
        SOURCES["MPII_Human_Pose"]["annotation_url"],
        "downloads/mpii_human_pose_v1_u12_2.zip",
    )
    mpii_extract_dir = Path(SOURCES["MPII_Human_Pose"]["local_dir"]) / "annotations"
    if count_files(mpii_extract_dir) == 0 and Path(mpii_zip["path"]).exists():
        mpii_extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(mpii_zip["path"]) as archive:
            archive.extractall(mpii_extract_dir)
    SOURCES["MPII_Human_Pose"]["annotation_local_zip"] = mpii_zip
    SOURCES["MPII_Human_Pose"]["annotation_extract_dir"] = str(mpii_extract_dir)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": SOURCES,
        "local_counts": {
            name: count_files(source["local_dir"])
            for name, source in SOURCES.items()
        },
        "important_note": "This manifest tracks data availability. Large/manual datasets are not silently downloaded.",
    }
    Path("reports/public_dataset_sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
