"""Build a standalone macOS .app bundle and DMG from explicit application inputs only.

Run on macOS (e.g. GitHub Actions Apple Silicon runner) with the project venv.
Requires pyinstaller and application dependencies from requirements-lock.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

from PIL import Image


PUBLIC_ASSETS = (
    "PhotoCoach.ico",
    "PhotoCoach.png",
    "chevron-down.svg",
    "chevron-up.svg",
    "check.svg",
    "denali.jpg",
)
BLOCKED_SUFFIXES = {".arw", ".nef", ".photocoach", ".key", ".pem"}
BLOCKED_NAMES = {"settings.json", "recent_projects.json", ".env", "PROJECT_AUDIT_REPORT.md", "PhotoCoach-source.png"}


def _build_icns(png_path: Path, icns_path: Path, work_dir: Path) -> None:
    """Create a multi-resolution .icns using macOS iconutil."""
    iconset = work_dir / "PhotoCoach.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    img = Image.open(png_path).convert("RGBA")
    for size in (16, 32, 128, 256, 512):
        img.resize((size, size), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}.png")
        img.resize((size * 2, size * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}@2x.png")
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)


def _normalize_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    return machine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--verify", action="store_true", help="Run offscreen --self-check on built .app")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Build macOS bundles on macOS (e.g. GitHub Actions macos-15 runner).")

    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    arch = _normalize_arch()

    assets = output / "public-assets"
    assets.mkdir()
    for asset in PUBLIC_ASSETS:
        shutil.copy2(root / "src/photocoach/assets" / asset, assets / asset)

    icns_path = output / "PhotoCoach.icns"
    _build_icns(assets / "PhotoCoach.png", icns_path, output / "icon-work")

    packages = ["numpy", "rawpy", "pillow", "tifffile", "PySide6", "PySide6_Essentials", "shiboken6"]
    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--onedir", "--windowed",
        "--name", "PhotoCoach",
        "--osx-bundle-identifier", "com.photocoach.desktop",
        "--paths", str(root / "src"),
        "--icon", str(icns_path),
        "--distpath", str(output / "bundle"),
        "--workpath", str(output / "work"),
        "--specpath", str(output / "spec"),
        "--collect-submodules", "photocoach",
        "--add-data", f"{assets}:photocoach/assets",
        "--exclude-module", "PySide6.QtWebEngineWidgets",
        "--exclude-module", "PySide6.QtPdf",
        "--exclude-module", "pytest",
        "--exclude-module", "tkinter",
    ]
    for package in packages:
        command.extend(["--copy-metadata", package])
    command.append(str(root / "packaging/desktop_entry.py"))

    environment = dict(os.environ)
    for name in ("PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        environment.pop(name, None)

    with (output / "build.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

    app_bundle = output / "bundle/PhotoCoach.app"
    if not app_bundle.is_dir():
        raise RuntimeError(f"Expected macOS app bundle at {app_bundle}")

    resources = app_bundle / "Contents/Resources"
    licenses = resources / "licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    for package in [*packages, "PySide6_Addons", "pyinstaller"]:
        try:
            distribution = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        for file in distribution.files or ():
            if (
                any(part.lower() in ("licenses", "license", "copying", "notices") for part in file.parts)
                or file.name.lower().startswith(("license", "copying", "notice"))
            ):
                source = Path(distribution.locate_file(file))
                if source.is_file():
                    target = licenses / package / Path(*file.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)

    for extra_src, extra_name in (
        (root / "packaging/README-macOS.txt", "README-macOS.txt"),
        (root / "packaging/THIRD_PARTY_NOTICES.txt", "THIRD_PARTY_NOTICES.txt"),
        (root / "LICENSE", "LICENSE"),
    ):
        if extra_src.is_file():
            shutil.copy2(extra_src, resources / extra_name)

    info = dict(
        version=version,
        platform="macos",
        architecture=f"macos_{arch}",
        python=platform.python_version(),
        builder=importlib.metadata.version("pyinstaller"),
        dependencies={p: importlib.metadata.version(p) for p in packages},
        asset_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(assets.iterdir())},
        source_hash_format="sha256-lf",
        source_sha256={
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted((root / "src/photocoach").rglob("*.py"))
        },
    )
    (resources / "build-info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    for path in app_bundle.rglob("*"):
        if path.is_file():
            assert path.suffix.lower() not in BLOCKED_SUFFIXES, path.name
            assert path.name not in BLOCKED_NAMES, path.name

    # Ad-hoc sign so Apple Silicon macOS launches cleanly without invalid signatures.
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app_bundle)], check=True)

    if args.verify:
        results = output / "self-check"
        verify_env = dict(environment)
        verify_env["QT_QPA_PLATFORM"] = "offscreen"
        verify_env["HOME"] = str(output / "isolated-home")
        (output / "isolated-home").mkdir(parents=True, exist_ok=True)
        exe = app_bundle / "Contents/MacOS/PhotoCoach"
        proc = subprocess.run(
            [str(exe), "--self-check", str(results)],
            cwd=output,
            env=verify_env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        (output / "self-check.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"macOS bundle self-check failed ({proc.returncode}); see self-check.log")
        report = json.loads((results / "report.json").read_text(encoding="utf-8"))
        assert report["frozen"] and report["version"] == version, report

    dmg_staging = output / "dmg-staging"
    dmg_staging.mkdir()
    shutil.copytree(app_bundle, dmg_staging / "PhotoCoach.app", symlinks=True)
    os.symlink("/Applications", dmg_staging / "Applications")
    for extra_src, extra_name in (
        (root / "packaging/README-macOS.txt", "README-macOS.txt"),
        (root / "packaging/THIRD_PARTY_NOTICES.txt", "THIRD_PARTY_NOTICES.txt"),
        (root / "LICENSE", "LICENSE"),
    ):
        if extra_src.is_file():
            shutil.copy2(extra_src, dmg_staging / extra_name)

    dmg = output / f"PhotoCoach-{version}-macos-{arch}.dmg"
    subprocess.run(
        ["hdiutil", "create", "-volname", "PhotoCoach", "-srcfolder", str(dmg_staging), "-ov", "-format", "UDZO", str(dmg)],
        check=True,
    )
    digest = hashlib.sha256(dmg.read_bytes()).hexdigest()
    (output / "SHA256SUMS.txt").write_text(f"{digest}  {dmg.name}\n", encoding="utf-8")
    print(json.dumps(dict(archive=str(dmg), bytes=dmg.stat().st_size, sha256=digest), indent=2))


if __name__ == "__main__":
    main()
