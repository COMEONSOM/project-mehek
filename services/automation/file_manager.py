# services/automation/file_manager.py
"""
Safe Local File & Document Management.

Supports searching PDFs/documents, listing recent files, creating folders,
renaming/copying/moving files, organizing folders, extracting ZIP archives,
and finding duplicate files via SHA-256.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.automation.desktop import _KNOWN_FOLDERS, _resolve_folder


class FileManager:
    """Deterministic, safe local file operations."""

    def search_documents(
        self,
        query: str = "",
        *,
        extension: Optional[str] = None,
        folder: Optional[str] = None,
        max_results: int = 20,
        sort_by_recent: bool = False,
        latest_only: bool = False,
    ) -> Dict[str, Any]:
        needle = (query or "").strip().lower()
        ext = (extension or "").strip().lower()
        if ext and not ext.startswith("."):
            ext = f".{ext}"

        roots = (
            [_resolve_folder(folder)]
            if folder
            else [
                _KNOWN_FOLDERS["downloads"],
                _KNOWN_FOLDERS["documents"],
                _KNOWN_FOLDERS["desktop"],
            ]
        )

        matched_paths: List[Path] = []
        max_results = max(1, min(int(max_results), 50))
        visited = 0

        for root in roots:
            if not root.exists() or not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".")
                    and d.lower() not in {"node_modules", "__pycache__", ".venv", "venv"}
                ]
                for fname in filenames:
                    visited += 1
                    low = fname.lower()
                    if ext and not low.endswith(ext):
                        continue
                    if needle and needle not in low:
                        continue
                    matched_paths.append(Path(dirpath) / fname)
                    if not (sort_by_recent or latest_only) and len(matched_paths) >= max_results:
                        break
                if (
                    not (sort_by_recent or latest_only) and len(matched_paths) >= max_results
                ) or visited >= 6000:
                    break
            if (
                not (sort_by_recent or latest_only) and len(matched_paths) >= max_results
            ) or visited >= 6000:
                break

        if sort_by_recent or latest_only:
            matched_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        label = "PDF file" if ext == ".pdf" else "document"
        if not matched_paths:
            scope = f" in {folder}" if folder else ""
            return {
                "success": False,
                "message": f"No matching {label}s were found{scope}.",
                "matches": [],
            }

        if latest_only:
            newest = matched_paths[0]
            mod_str = datetime.fromtimestamp(newest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            return {
                "success": True,
                "message": f"Latest {label}: {newest.name} | Path: {newest} | Modified: {mod_str}",
                "matches": [str(newest)],
                "latest_file": {
                    "name": newest.name,
                    "path": str(newest),
                    "modified": mod_str,
                },
            }

        selected = matched_paths[:max_results]
        top = selected[0]
        top_mod = datetime.fromtimestamp(top.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        return {
            "success": True,
            "message": (
                f"Found {len(selected)} {label}(s). "
                f"Newest: {top.name} | Path: {top} | Modified: {top_mod}"
            ),
            "matches": [str(p) for p in selected],
            "latest_file": {
                "name": top.name,
                "path": str(top),
                "modified": top_mod,
            },
        }

    def recent_files(self, folder: str = "downloads", limit: int = 10) -> Dict[str, Any]:
        target = _resolve_folder(folder)
        if not target.exists() or not target.is_dir():
            return {"success": False, "message": f"Folder not found: {target}", "files": []}

        files = [p for p in target.iterdir() if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        out = [
            {
                "name": p.name,
                "path": str(p),
                "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                "size_bytes": p.stat().st_size,
            }
            for p in files[: max(1, min(limit, 50))]
        ]
        return {
            "success": True,
            "message": f"Found {len(out)} recent file(s) in {target.name}.",
            "files": out,
        }

    def create_folder(self, folder_path: str) -> Dict[str, Any]:
        target = Path(folder_path).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        return {"success": True, "message": f"Created folder {target}.", "path": str(target)}

    def rename_file(self, source_path: str, new_name: str) -> Dict[str, Any]:
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            return {"success": False, "message": f"Source not found: {src}"}
        clean_name = Path(new_name).name
        if not clean_name:
            return {"success": False, "message": "New filename cannot be empty."}
        dst = src.with_name(clean_name)
        if dst.exists():
            return {"success": False, "message": f"Target already exists: {dst}"}
        src.rename(dst)
        return {"success": True, "message": f"Renamed {src.name} to {dst.name}.", "path": str(dst)}

    def copy_file(self, source_path: str, destination_path: str) -> Dict[str, Any]:
        src = Path(source_path).expanduser().resolve()
        dst = Path(destination_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            return {"success": False, "message": f"Source file not found: {src}"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return {"success": True, "message": f"Copied {src.name} to {dst}.", "path": str(dst)}

    def move_file(self, source_path: str, destination_path: str) -> Dict[str, Any]:
        src = Path(source_path).expanduser().resolve()
        dst = Path(destination_path).expanduser().resolve()
        if not src.exists():
            return {"success": False, "message": f"Source not found: {src}"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return {"success": True, "message": f"Moved {src.name} to {dst}.", "path": str(dst)}

    def organize_folder(self, folder: str) -> Dict[str, Any]:
        """Organize files in a folder into subdirectories by file category."""
        target = _resolve_folder(folder)
        if not target.exists() or not target.is_dir():
            return {"success": False, "message": f"Folder not found: {target}"}

        categories = {
            "Documents": {".pdf", ".docx", ".doc", ".txt", ".md", ".xlsx", ".csv", ".pptx"},
            "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"},
            "Archives": {".zip", ".rar", ".7z", ".tar", ".gz"},
            "Audio": {".mp3", ".wav", ".flac", ".ogg", ".m4a"},
            "Video": {".mp4", ".mkv", ".mov", ".avi"},
        }
        moved = 0
        for item in list(target.iterdir()):
            if not item.is_file():
                continue
            ext = item.suffix.lower()
            dest_cat = "Other"
            for cat, exts in categories.items():
                if ext in exts:
                    dest_cat = cat
                    break
            dest_dir = target / dest_cat
            dest_dir.mkdir(exist_ok=True)
            dest_file = dest_dir / item.name
            if not dest_file.exists():
                shutil.move(str(item), str(dest_file))
                moved += 1

        return {
            "success": True,
            "message": f"Organized {moved} file(s) in {target}.",
            "moved_count": moved,
        }

    def extract_zip(self, zip_path: str, destination_folder: Optional[str] = None) -> Dict[str, Any]:
        src = Path(zip_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            return {"success": False, "message": f"ZIP file not found: {src}"}
        dest = (
            Path(destination_folder).expanduser().resolve()
            if destination_folder
            else src.with_suffix("")
        )
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            # Zip-slip path traversal guard
            for member in zf.namelist():
                member_path = (dest / member).resolve()
                if not str(member_path).startswith(str(dest)):
                    return {"success": False, "message": f"Blocked unsafe ZIP entry: {member}"}
            zf.extractall(dest)
        return {"success": True, "message": f"Extracted {src.name} to {dest}.", "path": str(dest)}

    def find_duplicates(self, folder: str = "downloads") -> Dict[str, Any]:
        target = _resolve_folder(folder)
        if not target.exists() or not target.is_dir():
            return {"success": False, "message": f"Folder not found: {target}", "duplicates": []}

        by_size: Dict[int, List[Path]] = defaultdict(list)
        for item in target.rglob("*"):
            if item.is_file():
                by_size[item.stat().st_size].append(item)

        by_hash: Dict[str, List[str]] = defaultdict(list)
        for size, paths in by_size.items():
            if len(paths) < 2 or size == 0:
                continue
            for p in paths:
                digest = self._sha256(p)
                by_hash[digest].append(str(p))

        duplicates = [paths for paths in by_hash.values() if len(paths) >= 2]
        return {
            "success": True,
            "message": f"Found {len(duplicates)} duplicate file group(s) in {target.name}.",
            "duplicates": duplicates,
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
