"""Download CC0 photo textures that make the synthetic courts look real.

`synth_scene.py` uses them for the floor, the walls, and what the glass reflects. Every asset is
CC0 (public domain dedication), from ambientCG or Poly Haven, so frames rendered with them carry
no rights and no attribution duty. The download writes a ledger of asset IDs next to the images.

Without this library the renderer falls back to procedural textures.

Run:
  python fetch_cc0_textures.py --out "$RALLYIQ_DATA"/textures
  export RALLYIQ_TEXTURES="$RALLYIQ_DATA"/textures
"""
import argparse
import io
import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

AMBIENTCG_API = "https://ambientcg.com/api/v2/full_json"
POLYHAVEN_API = "https://api.polyhaven.com/assets"
USER_AGENT = "court-texture-fetch/1.0"
SIDE = 512

# (library folder, ambientCG search term, how many)
AMBIENTCG_QUERIES = [
    ("floor", "wood floor", 60),
    ("floor", "planks", 20),
    ("wall", "plaster", 30),
    ("wall", "painted plaster", 20),
    ("wall", "concrete", 20),
]
# (library folder, Poly Haven asset type, category, how many)
POLYHAVEN_QUERIES = [("scene", "hdris", "indoor", 80)]


def _get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _save_square(image, path):
    """Centre-crop to a square and store at `SIDE` pixels."""
    image = image.convert("RGB")
    side = min(image.size)
    left, top = (image.size[0] - side) // 2, (image.size[1] - side) // 2
    image.crop((left, top, left + side, top + side)).resize((SIDE, SIDE), Image.LANCZOS).save(path, quality=90)


def fetch_ambientcg(folder, query, limit, out, ledger):
    params = urllib.parse.urlencode({"type": "Material", "q": query, "limit": limit, "include": "downloadData"})
    assets = json.loads(_get(f"{AMBIENTCG_API}?{params}"))["foundAssets"]
    for asset in assets:
        asset_id = asset["assetId"]
        target = out / folder / f"{asset_id}.jpg"
        if target.is_file():
            continue
        downloads = (asset.get("downloadFolders", {}).get("default", {})
                     .get("downloadFiletypeCategories", {}).get("zip", {}).get("downloads", []))
        link = next((d["fullDownloadPath"] for d in downloads if d["attribute"] == "1K-JPG"), None)
        if link is None:
            continue
        try:
            archive = zipfile.ZipFile(io.BytesIO(_get(link)))
            name = next(n for n in archive.namelist() if n.endswith("_Color.jpg"))
            _save_square(Image.open(io.BytesIO(archive.read(name))), target)
        except Exception as error:  # one bad asset must not stop the library
            print(f"skipped {asset_id}: {error}")
            continue
        ledger[f"{folder}/{asset_id}.jpg"] = {"source": "ambientcg.com", "asset": asset_id, "license": "CC0-1.0"}
        print(f"{folder}/{asset_id}")


def fetch_polyhaven(folder, asset_type, category, limit, out, ledger):
    params = urllib.parse.urlencode({"t": asset_type, "c": category})
    assets = sorted(json.loads(_get(f"{POLYHAVEN_API}?{params}")))[:limit]
    for asset_id in assets:
        target = out / folder / f"{asset_id}.jpg"
        if target.is_file():
            continue
        try:
            preview = _get(f"https://cdn.polyhaven.com/asset_img/primary/{asset_id}.png?height=780")
            _save_square(Image.open(io.BytesIO(preview)), target)
        except Exception as error:
            print(f"skipped {asset_id}: {error}")
            continue
        ledger[f"{folder}/{asset_id}.jpg"] = {"source": "polyhaven.com", "asset": asset_id, "license": "CC0-1.0"}
        print(f"{folder}/{asset_id}")


def main():
    ap = argparse.ArgumentParser(description="Download CC0 textures for the synthetic court renderer.")
    ap.add_argument("--out", required=True, help="texture library directory, outside the repository")
    args = ap.parse_args()
    out = Path(args.out)
    for folder in ("floor", "wall", "scene"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    ledger_path = out / "textures.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
    for folder, query, limit in AMBIENTCG_QUERIES:
        fetch_ambientcg(folder, query, limit, out, ledger)
        ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True))
    for folder, asset_type, category, limit in POLYHAVEN_QUERIES:
        fetch_polyhaven(folder, asset_type, category, limit, out, ledger)
        ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True))
    print(f"{len(ledger)} textures in {out}")


if __name__ == "__main__":
    main()
