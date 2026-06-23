from __future__ import annotations

import os
from pathlib import Path

import requests


ELLIPTIC_PERSISTENT_ID = "doi:10.7910/DVN/YHPLZA"


def download_elliptic(output: str | Path = "data/raw/elliptic") -> list[Path]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = requests.get(
        "https://dataverse.harvard.edu/api/datasets/:persistentId/",
        params={"persistentId": ELLIPTIC_PERSISTENT_ID}, timeout=60,
    )
    metadata.raise_for_status()
    files = metadata.json()["data"]["latestVersion"]["files"]
    written: list[Path] = []
    for item in files:
        data_file = item["dataFile"]
        name = Path(data_file["filename"]).name
        target = output / name
        with requests.get(f"https://dataverse.harvard.edu/api/access/datafile/{data_file['id']}", stream=True, timeout=300) as response:
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
        written.append(target)
    return written


def download_ieee(output: str | Path = "data/raw/ieee-cis") -> Path:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:
        raise RuntimeError("install kaggle and configure KAGGLE_USERNAME/KAGGLE_KEY") from error
    if not (Path.home() / ".kaggle" / "kaggle.json").exists() and not os.getenv("KAGGLE_USERNAME"):
        raise RuntimeError("Kaggle credentials are required for IEEE-CIS")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files("ieee-fraud-detection", path=str(output), quiet=False)
    return output

