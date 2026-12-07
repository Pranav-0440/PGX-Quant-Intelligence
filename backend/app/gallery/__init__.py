"""Failure Gallery package exposing curated empirical cases and execution helper."""

from app.gallery.registry import GALLERY_CASES, get_gallery_case, get_gallery_cases
from app.gallery.runner import build_engine_config, run_gallery_case
from app.gallery.schemas import GalleryCase, GalleryVerdict

__all__ = [
    "GALLERY_CASES",
    "GalleryCase",
    "GalleryVerdict",
    "build_engine_config",
    "get_gallery_case",
    "get_gallery_cases",
    "run_gallery_case",
]
