"""Shared setup for the mesh generation drivers.

Importing this module makes ``src/`` importable (``import mesh``, ``import distmesh``)
and provides the default output folder for generated meshes.
"""
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRECTORY = REPOSITORY_ROOT / "src"
OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "meshes"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))


def output_path(file_name, output_directory=None):
    """Path of ``file_name`` inside the output folder (created if needed)."""
    directory = Path(output_directory) if output_directory else OUTPUT_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    return directory / file_name
