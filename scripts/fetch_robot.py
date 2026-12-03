"""Fetch the vendor robot revision used in Stage 2 and Stage 3."""

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def xml_sha256(contents):
    return hashlib.sha256(contents.replace(b"\r\n", b"\n")).hexdigest()


def main():
    config = json.loads((ROOT / "configs/robot_asset.json").read_text(encoding="utf-8"))
    dest = ROOT / "robot_description/vendor/rpo_description"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or not any(dest.iterdir()):
        slug = config["repository"].removeprefix("https://github.com/").removesuffix(".git")
        url = f"https://codeload.github.com/{slug}/zip/{config['revision']}"
        with urlopen(url, timeout=60) as response, ZipFile(io.BytesIO(response.read())) as archive:
            files = [item for item in archive.infolist() if not item.is_dir()]
            for rel, expected in config["sha256"].items():
                name = next(item.filename for item in files if item.filename.partition("/")[2] == rel)
                if xml_sha256(archive.read(name)) != expected:
                    raise SystemExit(f"Downloaded asset hash mismatch for {rel}.")
            for item in files:
                relative = PurePosixPath(item.filename.partition("/")[2])
                if relative.is_absolute() or ".." in relative.parts or any("\\" in p or ":" in p for p in relative.parts):
                    raise SystemExit("Unexpected path in robot asset archive.")
                target = dest.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))
    for relative, expected in config["sha256"].items():
        path = dest / relative
        if not path.is_file() or xml_sha256(path.read_bytes()) != expected:
            raise SystemExit(f"Vendor asset mismatch for {relative}. Expected revision {config['revision']}.")
    if not any(p.is_file() for p in (dest / "meshes").glob("*")):
        raise SystemExit("The pinned checkout is missing its robot meshes.")
    print(f"Verified RPO robot files from {config['revision'][:12]}.")


if __name__ == "__main__":
    main()
