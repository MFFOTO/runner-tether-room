# -*- coding: utf-8 -*-
"""
Operator UI for the merged crop + grade pipeline.

Serves a local page on 127.0.0.1 that lets the operator:
  * browse for and pick the folder to monitor,
  * browse for and pick the folder for the finished retouched photos,
  * start and stop the run and watch both stages live,
  * pick a look from the available LUTs, previewed on this event's own crops,
  * enlarge any preview,
  * change the look at any time -- which never pauses cropping.

Deliberately a local page rather than anything hosted: this runs on a laptop at
a venue where the internet may be absent, and it has to read crops straight off
the local disk.
"""

from __future__ import annotations

import io
import json
import mimetypes
import string
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

import lut as lutlib
import theme
from merged_suite import VERSION, MergedSuite, Pipeline, apply_crop_policy

PORT = 8771                       # version 1 uses 8770, so both can be open
THUMB_H = 460
BIG_H = 1500
RAIL_H = 66
SAMPLES = 4
MANIFEST = "delivery.txt"
# Where the delivery note goes by default. Set per machine in
# settings_merged.json under merged.note_dir; "" puts it beside the photos.
DEFAULT_NOTE_DIR = ""
BOGUS_SPOT = "bogus"
BOGUS_IMAGES = "999999"


# The settings the page can change besides the original five, which set_settings
# checks by hand: name -> (path in the settings file, kind, low, high, scale, label).
# "scale" is what the page's number is divided by before it is stored.
EXTRA_SETTINGS: Dict[str, tuple] = {
    "safe_zone_percent": (("selection_filters", "safe_zone_percent"), float, 0, 40, 1, "distance from the photo's edge"),
    "premium_score": (("quality_scoring", "classes", "premium"), float, 40, 100, 1, "Premium score"),
    "target_height": (("image_quality", "target_height"), int, 1000, 8000, 1, "image height"),
    "jpeg_quality": (("image_quality", "jpeg_quality"), int, 60, 100, 1, "JPEG quality"),
    "sharpening": (("image_quality", "sharpening"), ("none", "light", "medium", "strong"), None, None, 1, "sharpening"),
    "lut_strength_pct": (("lut", "strength"), float, 0, 100, 100, "look strength"),
    "batch_size": (("merged", "premium_batch_size"), int, 1, 5000, 1, "crops per folder"),
    "conf_pct": (("selection_filters", "conf_threshold"), float, 5, 95, 100, "detection confidence"),
    "pre_check": (("pre_check", "enabled"), bool, None, None, 1, "pre-check"),
    "reject_fence": (("selection_filters", "hard_reject_fence"), bool, None, None, 1, "fence check"),
    "recursive": (("merged", "recursive"), bool, None, None, 1, "subfolders"),
}


def _merge_into(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge `new` into `base` in place: the engine holds on to its dicts."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge_into(base[k], v)
        else:
            base[k] = v
    return base


class App:
    """Everything the UI needs, and the only thing that touches the pipeline."""

    once = False                     # this run: work through a folder (True) or watch it
    grade = True                     # False: crops only -- no look, no delivery note

    def __init__(self, config: str):
        self.config = config
        self.suite: Optional[MergedSuite] = None
        self.pipe: Optional[Pipeline] = None
        self.thread: Optional[threading.Thread] = None
        self.status = "loading"          # loading -> ready -> running -> stopped
        self._switching = False          # a folder change is in progress
        self.last_out = ""               # last confirmed destination, offered again after a switch
        self.error = ""
        self.watch = ""
        self.out = ""
        self.started_at = 0.0
        self._tiles: Dict[str, bytes] = {}
        self._samples: List[np.ndarray] = []
        self._sample_names: List[str] = []
        self._sample_lock = threading.Lock()
        self._sampled_from = 0            # crops present when samples were drawn
        self._warming = False
        self.job = {"spot": "", "order": "", "desc": ""}
        self._manifest_lock = threading.Lock()
        self._manifest_lines = 0
        self.note_dir = DEFAULT_NOTE_DIR    # where the bulk loader reads it from
        self.note_name = MANIFEST
        threading.Thread(target=self._boot, daemon=True).start()

    def _boot(self) -> None:
        try:
            self.suite = MergedSuite(self.config)
            self.suite.init_lut()
            self.suite.start_processes()
            configured = str(self.suite.cfg["merged"].get("note_dir", "") or "").strip()
            if configured:
                self.note_dir = configured
            self.status = "ready"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "error"

    # ---------------- folders ----------------
    @staticmethod
    def browse(path: str) -> Dict[str, Any]:
        """Drives when no path; otherwise subfolders, with a JPEG count so the
        operator can confirm a folder holds photos before choosing it."""
        if not path:
            drives = [f"{d}:\\" for d in string.ascii_uppercase
                      if Path(f"{d}:\\").exists()]
            return {"path": "", "parent": None, "dirs": drives, "images": 0}
        p = Path(path)
        if not p.exists() or not p.is_dir():
            return {"path": path, "parent": str(p.parent), "dirs": [], "images": 0,
                    "error": "not a folder"}
        dirs, images = [], 0
        try:
            for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                try:
                    if c.is_dir():
                        dirs.append(c.name)
                    elif c.suffix.lower() in (".jpg", ".jpeg"):
                        images += 1
                except OSError:
                    continue        # one entry Windows will not describe (a protected folder)
        except OSError as exc:
            return {"path": path, "parent": str(p.parent), "dirs": [], "images": 0,
                    "error": str(exc)}
        parent = str(p.parent) if p.parent != p else ""
        return {"path": str(p), "parent": parent, "dirs": dirs, "images": images}

    _RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                 *(f"LPT{i}" for i in range(1, 10))}

    @classmethod
    def make_folder(cls, parent: str, name: str) -> Dict[str, Any]:
        """Create `name` inside `parent`, for the folder browser's New folder
        button. One level only: the name may not contain a path."""
        name = (name or "").strip()
        if not parent or not Path(parent).is_dir():
            return {"ok": False, "error": "open a folder first, then create the new one inside it"}
        if not name or name in (".", ".."):
            return {"ok": False, "error": "type a name for the new folder"}
        if any(c in name for c in '\\/:*?"<>|') or any(ord(c) < 32 for c in name):
            return {"ok": False, "error": 'a folder name cannot contain  \\ / : * ? " < > |'}
        if name.endswith((".", " ")) or name.split(".")[0].upper() in cls._RESERVED:
            return {"ok": False, "error": "Windows does not allow that name"}
        if len(name) > 100:
            return {"ok": False, "error": "that name is too long"}
        target = Path(parent) / name
        existed = target.is_dir()
        try:
            target.mkdir(exist_ok=True)
        except OSError as exc:
            return {"ok": False, "error": f"could not create the folder: {exc}"}
        return {"ok": True, "path": str(target), "existed": existed}

    # ---------------- run control ----------------
    def start(self, watch: str, recrop: bool = False, once: bool = False,
              grade: bool = True) -> Dict[str, Any]:
        """Only the watched folder is needed to begin. Where the finished
        photos go is asked for later, when there are crops to look at."""
        if self.status == "running":
            return {"ok": False, "error": "already running"}
        if not self.suite:
            return {"ok": False, "error": "still loading the model"}
        if not watch or not Path(watch).is_dir():
            return {"ok": False, "error": "pick a folder to monitor"}
        try:
            w, work = self.suite.prepare_watch(watch)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        self.watch, self.out = str(w), ""
        self.suite.cfg["merged"]["stop_when_idle_sec"] = 0     # UI runs until stopped
        self.suite.ui_mode = True          # never prompt on stdin; wait for the page
        self.once, self.grade = bool(once), bool(grade)
        self.error = ""
        self.reset_samples()               # previews must not show an earlier folder's crops
        if self.suite.cfg.get("lut", {}).get("enabled", True) and self.suite._available_luts():
            # Every run chooses its look anew. Left over from an earlier run, the old
            # one could be applied to the first batch before the new one is set.
            self.suite._lut_asked = False
            self.suite.look_event.clear()
        if not self.grade:
            self.suite._lut_name = None
        self.pipe = Pipeline(self.suite, w, None, work, recrop=recrop, once=self.once)
        if self.pipe.unresumed:            # offer the folder those crops were meant for
            self.last_out = self.pipe._read_target() or self.last_out
        self.started_at = time.time()
        self.status = "running"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return {"ok": True}

    def change_watch(self, watch: str) -> Dict[str, Any]:
        """Point the run at a different folder without closing the program.

        The current run is stopped the normal way (in-flight photos finish, the
        queue is delivered if it can be) and a fresh run is started on the new
        folder. Also works from the stopped state, as a way to start again.
        Runs on its own thread: the old run can take a few seconds to drain,
        and the page should not sit waiting on the request."""
        if self._switching:
            return {"ok": False, "error": "already switching"}
        if self.status not in ("running", "stopped"):
            return {"ok": False, "error": "nothing is running yet -- use Start watching"}
        if not watch or not Path(watch).is_dir():
            return {"ok": False, "error": "that is not a folder"}
        try:
            same = bool(self.watch) and Path(watch).resolve() == Path(self.watch).resolve()
        except OSError:
            same = False
        if same and self.status == "running":
            return {"ok": False, "error": "already watching that folder"}
        self._switching = True
        threading.Thread(target=self._switch, args=(watch,), name="switch-folder",
                         daemon=True).start()
        return {"ok": True}

    def _switch(self, watch: str) -> None:
        try:
            old_pipe, old_thread = self.pipe, self.thread
            if old_pipe is not None and old_thread is not None and old_thread.is_alive():
                old_pipe.request_stop()
                old_thread.join()          # run() delivers what it can, then returns
            self.error = ""
            self.reset_samples()           # previews must not show the old folder's crops
            res = self.start(watch, once=self.once, grade=self.grade)
            if res.get("ok"):
                if self.pipe:
                    self.pipe.note(f"switched to {watch}")
            else:
                self.error = str(res.get("error") or "could not switch folder")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._switching = False

    def _run(self) -> None:
        try:
            self.pipe.run()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.status = "stopped"

    def stop(self) -> Dict[str, Any]:
        if self.pipe:
            self.pipe.request_stop()
        return {"ok": True}

    def set_cropping(self, on: bool) -> Dict[str, Any]:
        if not self.pipe or self.status != "running":
            return {"ok": False, "error": "not running"}
        self.pipe.set_cropping(bool(on))
        return {"ok": True, "cropping_on": bool(on)}

    def skip_delivery(self) -> Dict[str, Any]:
        if not self.pipe or not self.pipe.stopping:
            return {"ok": False, "error": "not stopping"}
        self.pipe.skip_delivery()
        return {"ok": True}

    def resume(self) -> Dict[str, Any]:
        """Start again on the same folder after Stop. Photos already cropped
        are skipped (the work folder remembers them), and the destination, look
        and job details from before are put back, so it carries on as it was
        rather than asking again. It is the same event, not a new one."""
        if self.status != "stopped" or self._switching:
            return {"ok": False, "error": "nothing to resume"}
        if not self.watch or not Path(self.watch).is_dir():
            return {"ok": False, "error": "the monitored folder is gone"}
        out, look, job = self.last_out, (self.suite._lut_name if self.suite else None), dict(self.job)
        note_dir, note_name = self.note_dir, self.note_name
        asked = bool(self.suite._lut_asked) if self.suite else False
        self.error = ""
        res = self.start(self.watch, once=self.once, grade=self.grade)
        if not res.get("ok"):
            return res
        restored = False
        if out and asked:
            r = self.set_delivery(look or "__none__", out, "", job.get("spot", ""), job.get("order", ""),
                                  job.get("desc", ""), note_dir, note_name)
            restored = bool(r.get("ok"))
        if self.pipe:
            self.pipe.note("resumed where it stopped" + ("" if restored else " -- choose the look and destination again"))
        return {"ok": True, "restored": restored}

    # ---------------- state for the UI ----------------
    def state(self) -> Dict[str, Any]:
        s: Dict[str, Any] = {
            "status": self.status, "error": self.error, "switching": self._switching,
            "last_out": self.last_out, "grade": self.grade,
            "watch": self.watch, "out": self.out,
            "luts": [p.name for p in (self.suite._available_luts() if self.suite else [])],
            "look": (self.suite._lut_name if self.suite else None),
            "asked": bool(self.suite._lut_asked) if self.suite else False,
            "batch_size": int(self.suite.cfg["merged"]["premium_batch_size"]) if self.suite else 100,
            "workers": int(self.suite.cfg["performance"].get("workers", 0)) if self.suite else 0,
            "crop_processes": (self.suite.crop_pool.ready_count
                               if self.suite and getattr(self.suite, "crop_pool", None) else 0),
            "stopping": False, "cropping_on": True, "in_flight": 0, "known_skipped": 0,
            "avg_photo_ms": 0, "skipped_early": 0,
        }
        p = self.pipe
        if p:
            with p.lock:
                queued = len(p.pending)
                cropped = p.crops_done
            s.update({
                # "cropped" is progress through the folder, including photos an
                # earlier run already did; "cropped_run" is this run's own work,
                # which is what rates are measured on.
                "cropped": cropped + p.skipped_known, "cropped_run": cropped, "queued": queued,
                "delivered": p.delivered, "batches": p.batches_done,
                "failed": len(p.quarantined),
                "seen": len(p.seen),
                "elapsed": (p.ended_at or time.time()) - self.started_at,
                "once": p.once, "completed": p.completed, "all_cropped": p.all_cropped.is_set(),
                "grading": bool(getattr(p, "grading_now", None)),
                "workers": int(getattr(p, "active_workers", 0)),
                "grading_on": bool(getattr(p, "grading_on").is_set()) if hasattr(p, "grading_on") else True,
                "want_workers": int(getattr(p, "desired_workers", 0)),
                "log": list(getattr(p, "ui_log", []))[-12:],
                "stopping": bool(p.stopping and self.status == "running"),
                "cropping_on": bool(p.cropping_on.is_set()),
                "in_flight": p.in_flight,
                "known_skipped": p.skipped_known,
                "avg_photo_ms": round(p.avg_photo_ms),
                "skipped_early": p.skipped_early,
            })
        else:
            s.update({"cropped": 0, "cropped_run": 0, "queued": 0, "delivered": 0, "batches": 0,
                      "seen": 0, "elapsed": 0, "grading": False, "log": [],
                      "grading_on": True, "want_workers": 0})
        # Crops cut in THIS run only. The work folder outlives a run, so its
        # contents may be another event's; previews and the setup prompt must
        # not be built on those.
        s["has_crops"] = bool(p and p._queued)
        # The one prompt: raised as soon as there are crops to judge a look on
        # and the destination is still unknown.
        s["needs_setup"] = bool((s["has_crops"] or (p and p.unresumed)) and self.status == "running"
                                and (not s["out"] or not s["asked"]))
        s["prefix"] = str(self.suite.cfg["merged"].get("batch_folder_prefix", "")) if self.suite else ""
        s["job"] = dict(self.job)
        mp = self.manifest_path()
        s["manifest"] = str(mp) if mp else ""
        s["note_dir"] = self.note_dir
        s["note_name"] = self.note_name
        s["manifest_lines"] = self._manifest_lines
        s["settings"] = self.get_settings()
        return s

    def _session_crops(self) -> List[Path]:
        """Premium crops cut since this run began, in name order."""
        p = self.pipe
        if not p:
            return []
        with p.lock:
            return [Path(x) for x in sorted(p._queued)]

    # ---------------- previews ----------------
    def _load_samples(self, force: bool = False) -> bool:
        """Crops spread evenly across everything cut so far.

        Previously these were chosen on first use and cached for the whole run.
        Early on that meant four crops out of the first handful -- effectively
        consecutive frames of the same runner. Re-drawing whenever the pool has
        grown keeps the spread honest.
        """
        with self._sample_lock:
            files = self._session_crops()
            if not files:
                return False
            total = len(files)
            grown = total >= self._sampled_from * 2
            if self._samples and not force and not grown:
                return True
            # Delivered crops may already be gone from the work folder; draw
            # from what is left, and keep showing the old samples if nothing is.
            files = [f for f in files if f.exists()]
            if not files:
                return bool(self._samples)
            idx = np.linspace(0, len(files) - 1, min(SAMPLES, len(files))).round().astype(int)
            picked, names = [], []
            for i in sorted(set(idx.tolist())):
                img = cv2.imread(str(files[i]))
                if img is None:
                    continue
                h, w = img.shape[:2]
                nw = max(1, round(w * THUMB_H / h))
                picked.append(cv2.resize(img, (nw, THUMB_H), interpolation=cv2.INTER_AREA))
                names.append(files[i].name)
            if not picked:
                return False
            self._samples, self._sample_names = picked, names
            self._sampled_from = total
            self._tiles = {}                 # cached tiles were of the old crops
        self._warm_rail()
        return True

    def _warm_rail(self) -> None:
        """Render the rail thumbnails ahead of the picker opening, so the looks
        appear at once instead of trickling in as sixteen separate requests."""
        if self._warming:
            return
        self._warming = True

        def work():
            try:
                for name in [p.name for p in self.suite._available_luts()]:
                    self.tile(name, 0, "rail")
            except Exception:
                pass
            finally:
                self._warming = False

        threading.Thread(target=work, name="warm-rail", daemon=True).start()

    def reset_samples(self) -> None:
        with self._sample_lock:
            self._samples = []
            self._sample_names = []
            self._sampled_from = 0
            self._tiles = {}

    def tile(self, lut: str, i: int, size: str = "thumb") -> Optional[bytes]:
        if not self._load_samples() or i >= len(self._samples):
            return None
        key = f"{lut}|{i}|{size}"
        hit = self._tiles.get(key)
        if hit:
            return hit
        img = self._samples[i]
        if size == "big":
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, round(w * BIG_H / h)), BIG_H),
                             interpolation=cv2.INTER_LANCZOS4)
        elif size == "rail":
            # The rail chip renders at 22x33 css px; sending a 460px-tall JPEG
            # for it was most of the wait when the picker opened.
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, round(w * RAIL_H / h)), RAIL_H),
                             interpolation=cv2.INTER_AREA)
        if lut and lut != "__none__":
            try:
                parsed = self._parsed_cube(lut)
                # Trilinear straight onto the thumbnail. The .cube tables are
                # authored in RGB while cv2 hands us BGR, so convert around the
                # call -- feeding BGR in swaps red and blue and the result
                # looks stylised rather than obviously broken.
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                graded = lutlib.apply_lut(
                    rgb, parsed, float(self.suite.cfg["lut"].get("strength", 1.0)))
                img = cv2.cvtColor(graded, cv2.COLOR_RGB2BGR)
            except Exception:
                return None
        q = {"big": 82, "rail": 70}.get(size, 76)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            return None
        data = buf.tobytes()
        if len(self._tiles) > 160:
            self._tiles.clear()
        self._tiles[key] = data
        return data

    def _parsed_cube(self, name: str):
        cache = getattr(self, "_cubes", None)
        if cache is None:
            cache = self._cubes = {}
        if name not in cache:
            cache[name] = lutlib.parse_cube(
                Path(self.suite.cfg["lut"]["lut_folder"]) / name)
        return cache[name]

    def sample_caption(self, i: int) -> str:
        return self._sample_names[i] if i < len(self._sample_names) else ""

    def set_grading(self, on: bool) -> Dict[str, Any]:
        if not self.pipe:
            return {"ok": False, "error": "not running"}
        self.pipe.set_grading(bool(on))
        return {"ok": True, "grading_on": bool(on)}

    def resample(self) -> Dict[str, Any]:
        ok = self._load_samples(force=True)
        return {"ok": ok, "samples": list(self._sample_names)}

    # ---------------- delivery note ----------------
    def note_batch(self, batch_no: Optional[int], folder: str, images: int) -> None:
        """Append one line for a finished folder. Called once per folder, at
        the moment it closes, so the count is final when written -- the
        uploader can act on any line it sees."""
        if not self.out:
            return
        # The spot name carries the row number -- "test" becomes test1, test2,
        # ... -- and it matches the folder number, so a line identifies its
        # folder without needing a separate field.
        if batch_no is None:                  # a folder job: one folder, one row
            spot = folder
        else:
            spot = f'{self.job["spot"]}{batch_no}' if self.job["spot"] else str(batch_no)
        line = "\t".join([spot, self.job["order"],
                           str(images), self.job["desc"]])
        path = self.manifest_path()
        if path is None:
            return
        with self._manifest_lock:
            try:
                fresh = (not path.exists()) or path.stat().st_size == 0
            except OSError:
                fresh = True
            try:
                with open(path, "a", encoding="utf-8", newline="\n") as f:
                    if fresh:
                        # Fixed leading row; the order number is the real one,
                        # the rest is literal.
                        f.write("\t".join([BOGUS_SPOT, self.job["order"],
                                            BOGUS_IMAGES, BOGUS_SPOT]) + "\n")
                    f.write(line + "\n")
                self._manifest_lines += 1      # counts real folders only
            except OSError as exc:
                print(f"[WARN] could not append to {path}: {exc}")
                return
        if self.pipe:
            self.pipe.note(f"{folder}: {images} images written to {MANIFEST}")

    def manifest_path(self) -> Optional[Path]:
        base = self.note_dir or self.out
        if not base:
            return None
        name = (self.note_name or MANIFEST).strip() or MANIFEST
        if not name.lower().endswith(".txt"):
            name += ".txt"
        return Path(base) / name

    def set_job(self, spot: str, order: str, desc: str) -> None:
        clean = {"spot": (spot or "").strip().replace("\t", " "),
                 "order": (order or "").strip().replace("\t", " "),
                 "desc": (desc or "").strip().replace("\t", " ")}
        self.job = clean

    # ---------------- crop settings ----------------
    def get_settings(self) -> Dict[str, Any]:
        """The settings the page can change, as the engine holds them now."""
        if not self.suite:
            return {}
        cfg = self.suite.cfg
        sf, m = cfg["selection_filters"], cfg["merged"]
        extra: Dict[str, Any] = {}
        for name, (path, kind, _lo, _hi, scale, _label) in EXTRA_SETTINGS.items():
            node: Any = cfg
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
            if node is not None:
                extra[name] = (bool(node) if kind is bool else str(node) if isinstance(kind, tuple)
                               else round(float(node) * scale, 1))
        if not sf.get("enable_safe_zone", True):
            extra["safe_zone_percent"] = 0
        return {
            **extra,
            "keep_good": bool(m.get("keep_good_crops", False)),
            "delete_after": bool(m.get("delete_crops_after_delivery", True)),
            "skip_cut_off": bool(cfg.get("completeness_guard", {}).get("edge_truncation_guard", True)),
            "premium_min_sharpness": float(sf.get("premium_min_sharpness", 0)),
            "min_height_pct": round(float(sf.get("min_height_ratio", 0.15)) * 100.0, 1),
            "min_box_height_px": int(sf.get("min_box_height_px", 220)),
        }

    def set_settings(self, b: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, apply to the running engine (the next photo already uses
        them) and write them back to the settings file so they stick."""
        if not self.suite:
            return {"ok": False, "error": "still loading the model"}
        try:
            sharp = float(b.get("premium_min_sharpness"))
            height_pct = float(b.get("min_height_pct"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "a number field is not a number"}
        if not 0 <= sharp <= 5000:
            return {"ok": False, "error": "Premium sharpness must be between 0 (off) and 5000"}
        if not 1 <= height_pct <= 90:
            return {"ok": False, "error": "minimum runner height must be between 1 and 90 % of the photo"}
        extra: Dict[str, Any] = {}             # checked completely before anything is applied
        for name, (path, kind, lo, hi, scale, label) in EXTRA_SETTINGS.items():
            if name not in b:
                continue
            v = b[name]
            if kind is bool:
                v = bool(v)
            elif isinstance(kind, tuple):
                if v not in kind:
                    return {"ok": False, "error": f"{label} must be one of: {', '.join(kind)}"}
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    return {"ok": False, "error": f"{label} is not a number"}
                if not lo <= v <= hi:
                    return {"ok": False, "error": f"{label} must be between {lo} and {hi}"}
                v = int(round(v)) if kind is int else round(v / scale, 4)
            node = extra
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = v
        if "safe_zone_percent" in b:
            extra["selection_filters"]["enable_safe_zone"] = extra["selection_filters"]["safe_zone_percent"] > 0
        keep_good, delete_after = bool(b.get("keep_good")), bool(b.get("delete_after"))
        skip_cut_off = bool(b.get("skip_cut_off", True))
        cfg = self.suite.cfg
        strength_was = cfg.get("lut", {}).get("strength")
        _merge_into(cfg, extra)
        if cfg.get("lut", {}).get("strength") != strength_was:
            self.suite._lut_dense_name = None      # rebuilt for the next batch
            self._tiles = {}                       # previews showed the old strength
        if self.pipe and "premium_batch_size" in extra.get("merged", {}):
            self.pipe.batch_size = extra["merged"]["premium_batch_size"]
        cfg.setdefault("completeness_guard", {})["edge_truncation_guard"] = skip_cut_off
        cfg["selection_filters"]["premium_min_sharpness"] = sharp
        cfg["selection_filters"]["min_height_ratio"] = round(height_pct / 100.0, 4)
        cfg["merged"]["keep_good_crops"] = keep_good
        apply_crop_policy(cfg)                 # the engine's premium_only follows the switch
        cfg["merged"]["delete_crops_after_delivery"] = delete_after
        saved = self._persist(_merge_into(extra, {
            "selection_filters": {"premium_min_sharpness": sharp,
                                  "min_height_ratio": round(height_pct / 100.0, 4)},
            "merged": {"keep_good_crops": keep_good, "delete_crops_after_delivery": delete_after},
            "completeness_guard": {"edge_truncation_guard": skip_cut_off},
        }))
        if self.pipe:
            self.pipe.note(
                f"crop settings: Premium sharpness >= {sharp:g}, runner >= {height_pct:g}% of height, "
                f"Good crops {'kept' if keep_good else 'not saved'}")
        return {"ok": True, "saved": saved, "settings": self.get_settings()}

    def _persist(self, updates: Dict[str, Dict[str, Any]]) -> bool:
        """Merge `updates` into the settings file, touching nothing else.
        False if the file could not be written (the settings still apply for
        this session)."""
        path = Path(self.config)
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            _merge_into(data, updates)
            tmp = path.with_name(path.name + ".part")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
            return True
        except Exception as exc:
            print(f"[WARN] could not save crop settings to {path}: {exc}")
            return False

    def set_workers(self, n: Any) -> Dict[str, Any]:
        if not self.pipe:
            return {"ok": False, "error": "not running"}
        try:
            got = self.pipe.set_workers(int(n))
        except (TypeError, ValueError):
            return {"ok": False, "error": "not a number"}
        self.suite.cfg["performance"]["workers"] = got
        return {"ok": True, "workers": got}

    def set_delivery(self, lut: Optional[str], out: str, name: str = "",
                     spot: str = "", order: str = "", desc: str = "",
                     note_dir: str = "", note_name: str = "") -> Dict[str, Any]:
        """The answer to the one question the UI asks: which look, and where.
        Setting both together releases the batch that is waiting."""
        if not self.suite or not self.pipe:
            return {"ok": False, "error": "not running"}
        if not out:
            return {"ok": False, "error": "choose where to save the finished photos"}
        outp = Path(out)
        try:
            outp.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return {"ok": False, "error": f"cannot use that folder: {exc}"}
        if outp.resolve() == Path(self.watch).resolve():
            return {"ok": False, "error": "that is the folder being monitored"}
        # One name, two uses: the spot names the batch folders and opens each
        # row of the delivery note. Asking twice let them drift apart.
        clean = "".join(c for c in (spot or "").strip() if c not in '\\/:*?"<>|')
        was = str(self.suite.cfg["merged"].get("batch_folder_prefix", ""))
        self.suite.cfg["merged"]["batch_folder_prefix"] = clean
        if clean != was and self.pipe is not None and not self.pipe.once:
            nxt = self.pipe.batch_no
            label = f"{clean}{nxt}" if clean else str(nxt)
            self.pipe.note(f"batch folders now {label}, next ones follow")
        if self.pipe.out is None:
            self.pipe.out = outp          # first time: nothing is running yet
        elif Path(self.pipe.out) != outp:
            self.pipe.pending_out = outp  # applied at the next batch boundary
        self.out = str(outp)
        self.last_out = self.out
        self.set_job(spot, order, desc)
        configured = str(self.suite.cfg["merged"].get("note_dir", "") or "").strip()
        nd = (note_dir or "").strip() or configured or DEFAULT_NOTE_DIR or self.out
        try:
            Path(nd).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return {"ok": False, "error": f"cannot use that note folder: {exc}"}
        self.note_dir = nd
        self.note_name = (note_name or "").strip() or MANIFEST
        if not self.grade:
            lut = "__none__"
        # The note tells the bulk loader to pick a folder up. Plain crops are not
        # an order, so they never announce themselves there.
        self.pipe.on_batch_done = self.note_batch if self.grade else None
        n = self.pipe.resume_from_disk()      # nothing already cut is stranded
        self.pipe.unresumed = 0
        res = self.set_look(lut)
        if res.get("ok"):
            # Numbering continues after any folders already in the destination.
            n0 = max(self.pipe.batch_no, self.pipe._next_free_batch_no()) \
                if self.pipe.out is not None else self.pipe.batch_no
            self.pipe.note(f"delivering to {outp / clean if clean else outp}" if self.pipe.once else
                           f"delivering to {outp} as {clean}{n0}, {clean}{n0 + 1}, ...")
        return {"ok": bool(res.get("ok")), "look": res.get("look"),
                "out": self.out, "prefix": clean, "resumed": n}

    def set_look(self, name: Optional[str]) -> Dict[str, Any]:
        if not self.suite:
            return {"ok": False}
        if name is None or name == "__none__":
            self.suite._lut_name = None
            self.suite._lut_asked = True
            self.suite.look_event.set()          # release a waiting batch
            if self.pipe is not None:
                self.pipe.note(f"no look — from batch #{self.pipe.batch_no}")
            return {"ok": True, "look": None}
        ok = self.suite.change_lut(name)
        if ok and self.pipe is not None:
            self.pipe.note(f"look set to {name} — from batch #{self.pipe.batch_no}")
        return {"ok": ok, "look": self.suite._lut_name}


# ---------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Finish Room</title>
<!--@THEME_HEAD@-->
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>
/*@THEME_TOKENS@*/
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--ink);font:15px/1.5 var(--ui);
 -webkit-font-smoothing:antialiased}
.kicker{font-family:var(--mono);font-size:10px;letter-spacing:.17em;text-transform:uppercase;
 color:var(--dim);margin:0}
button{font:inherit;font-size:13.5px;font-weight:600;cursor:pointer;border-radius:6px;
 border:1px solid var(--line-hi);padding:8px 14px;background:var(--panel-2);color:var(--ink)}
button:hover{border-color:var(--muted)}
button.primary{background:var(--accent);color:var(--accent-ink);border-color:#f0be5e}
button.primary:hover{background:#eeb44a}
button.quiet{background:transparent;border-color:var(--line)}
button[disabled]{opacity:.4;cursor:not-allowed}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.bar{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:12px 22px;
 background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:30}
.brand{font-weight:700;white-space:nowrap}.brand span{color:var(--accent)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--dim);flex:none}
.dot.on{background:var(--live);animation:p 1.9s ease-in-out infinite}
.dot.err{background:var(--bad)}
@keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
.state{font-family:var(--mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;
 color:var(--muted)}
.spacer{flex:1}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 330px}
main{padding:22px;min-width:0}aside{border-left:1px solid var(--line);background:var(--panel);
 padding:20px 18px;display:flex;flex-direction:column;gap:20px;min-height:calc(100vh - 57px)}
.setup{display:grid;gap:14px;max-width:760px}
[hidden]{display:none!important}
.recrop{display:flex;align-items:center;gap:9px;margin-top:12px;font-size:13px}
.recrop+.hintx{display:block;margin:4px 0 0 26px}
.cs{display:grid;gap:11px}
.cs label{display:flex;align-items:center;gap:9px;font-size:13px;line-height:1.35}
.cs label.num{justify-content:space-between}
.cs input[type=number]{width:78px;font:inherit;font-family:var(--mono);font-size:12.5px;background:var(--ground);
 color:inherit;border:1px solid var(--line);border-radius:6px;padding:5px 7px;text-align:right}
.cs input[type=number]:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.cs .hintx{display:block;margin:-6px 0 0 26px}
.cs .num+.hintx{margin-left:0}
.cs .grp{margin:8px 0 0;padding-top:12px;border-top:1px solid var(--line)}
.cs .grp:first-child{margin:0;padding:0;border:0}
.cs select{font:inherit;font-size:12.5px;background:var(--ground);color:inherit;border:1px solid var(--line);
 border-radius:6px;padding:5px 7px}
.cs select:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.cs details{border-top:1px solid var(--line);padding-top:10px}
.cs summary{cursor:pointer;font-size:13px;font-weight:600}
.cs details>div{display:grid;gap:11px;margin-top:11px}
.modes{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0 4px}
.modes label{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:8px;
 padding:11px 13px;cursor:pointer}
.modes label:has(input:checked){border-color:var(--accent);background:var(--panel-2)}
.modes b{display:block;font-size:14px}.modes span span{color:var(--muted);font-size:12.5px;line-height:1.4;display:block}
@media(max-width:640px){.modes{grid-template-columns:1fr}}
.notice{display:flex;align-items:center;gap:14px;background:var(--panel);border:1px solid var(--accent);
 border-radius:9px;padding:14px 17px;margin-bottom:18px}
.notice div{flex:1;min-width:0;overflow-wrap:anywhere}.notice b{display:block}.notice span{color:var(--muted);font-size:13.5px}
.cs .cs-foot{display:flex;align-items:center;gap:10px}
.fld{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:14px 16px}
.fld h3{margin:6px 0 0;font-size:15px}
.fld .row{display:flex;gap:10px;align-items:center;margin-top:10px}
.fld .val{flex:1;min-width:0;font-family:var(--mono);font-size:12.5px;background:var(--panel-2);
 border:1px solid var(--line);border-radius:5px;padding:8px 10px;overflow:hidden;
 text-overflow:ellipsis;white-space:nowrap;color:var(--ink)}
.fld .val.empty{color:var(--dim)}
.flow{display:grid;grid-template-columns:1fr auto 1fr;gap:14px;margin-bottom:22px}
.stage{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:16px 17px}
.stage.active{border-color:var(--accent-dim)}
.stage h3{margin:7px 0 0;font-size:16px}.stage .sub{font-family:var(--mono);font-size:11px;
 color:var(--muted);margin-top:3px}
.nums{display:flex;gap:22px;margin-top:14px;flex-wrap:wrap}
.num .v{font-family:var(--mono);font-size:25px;font-weight:600;font-variant-numeric:tabular-nums}
.num .l{font-family:var(--mono);font-size:9.5px;letter-spacing:.11em;text-transform:uppercase;
 color:var(--dim);margin-top:3px}
.arrow{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;
 color:var(--dim);font-family:var(--mono);font-size:12px}.arrow .cnt{color:var(--accent);font-weight:600}
.meter{margin-top:14px}.meter .top{display:flex;justify-content:space-between;
 font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:6px}
.track{height:7px;background:var(--panel-3);border-radius:4px;overflow:hidden}
.fill{height:100%;background:var(--accent);border-radius:4px;transition:width .4s}
.meter.g .fill{background:var(--live)}
.card{background:var(--panel-2);border:1px solid var(--line);border-radius:9px;padding:15px 16px}
.card.look{padding:0;overflow:hidden}
.look-img{width:100%;aspect-ratio:2/3;object-fit:cover;display:block;background:#000;max-height:250px}
.look-body{padding:14px 16px 16px}.look-body h3{margin:0;font-size:20px}
.look-body .f{font-family:var(--mono);font-size:11.5px;color:var(--muted);margin-top:3px}
.rate{display:flex;justify-content:space-between;font-family:var(--mono);font-size:12px;
 color:var(--muted);padding:5px 0;border-bottom:1px solid var(--line)}
.rate:last-child{border-bottom:0}.rate b{color:var(--ink);font-variant-numeric:tabular-nums}
.log{font-family:var(--mono);font-size:11px;color:var(--muted);display:flex;
 flex-direction:column-reverse;gap:5px;max-height:190px;overflow-y:auto}
.log div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.scrim{position:fixed;inset:0;background:rgba(8,8,8,.82);z-index:50;display:none;padding:22px;
 overflow-y:auto}.scrim.on{display:block}
/* The folder browser opens FROM the picker, so it has to sit above it --
   equal z-index left it painting behind the sheet, invisible. */
#browse{z-index:60}
.sheet{max-width:1180px;margin:0 auto;background:var(--ground);border:1px solid var(--line-hi);
 border-radius:12px;overflow:hidden}
.sheet-head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:15px 20px;
 background:var(--panel);border-bottom:1px solid var(--line)}
.sheet-head h2{margin:0;font-size:17px;flex:1;min-width:150px}
.keep{display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:11.5px;
 color:var(--live);background:rgba(91,201,138,.09);border:1px solid #2f5c44;border-radius:20px;
 padding:5px 12px}
.chip{display:inline-flex;align-items:center;gap:8px;background:var(--panel-2);
 border:1px solid var(--accent-dim);border-radius:20px;padding:4px 12px 4px 5px;
 font-family:var(--mono);font-size:11.5px;color:var(--accent)}
.chip .sw{width:16px;height:24px;border-radius:3px;background:#000 center/cover no-repeat;
 border:1px solid rgba(255,255,255,.12);flex:none}
.wctl{display:inline-flex;align-items:center;gap:8px}
.wctl b{font-family:var(--mono);font-size:14px;min-width:22px;text-align:center;
 font-variant-numeric:tabular-nums}
button.tiny{padding:2px 9px;font-size:15px;line-height:1.2;font-weight:600}
.dest input{font:inherit;font-family:var(--mono);font-size:12.5px;background:var(--ground);
 border:1px solid var(--line);border-radius:5px;padding:7px 10px;color:var(--ink);width:150px}
.dest input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.hintx{font-family:var(--mono);font-size:11px;color:var(--dim)}
.dest.job{border-bottom:1px solid var(--line)}
.dest.job input{flex:1;min-width:110px;width:auto}
.dest.job #jobdesc{flex:2;min-width:160px}
.dest{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 20px;
 background:var(--panel-2);border-bottom:1px solid var(--line)}
.dest .val{flex:1;min-width:180px;font-family:var(--mono);font-size:12.5px;
 background:var(--ground);border:1px solid var(--line);border-radius:5px;padding:7px 10px;
 overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dest .val.empty{color:var(--dim)}
.sheet-body{display:grid;grid-template-columns:210px minmax(0,1fr)}
.looks{border-right:1px solid var(--line);max-height:70vh;overflow-y:auto;padding:8px;
 background:var(--panel)}
.lb2{display:flex;align-items:center;gap:9px;width:100%;padding:6px 8px;margin:1px 0;
 background:none;border:1px solid transparent;border-radius:5px;text-align:left;font-size:13px;
 font-weight:400}
.lb2:hover{background:var(--panel-3)}
.lb2[aria-current=true]{background:var(--accent);color:var(--accent-ink);border-color:#f0be5e;
 font-weight:600}
.lb2 img{width:22px;height:33px;object-fit:cover;border-radius:2px;background:#000;flex:none}
.lb2 .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lb2 .cur{font-family:var(--mono);font-size:9px;text-transform:uppercase;color:var(--dim)}
.lb2[aria-current=true] .cur{color:rgba(23,18,8,.6)}
.pv{padding:18px 20px 22px}
.pv-head{display:flex;align-items:flex-end;gap:14px;flex-wrap:wrap;margin-bottom:14px}
.pv-head h3{margin:0;font-size:23px}
.pv-actions{display:flex;gap:9px;margin-left:auto}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:13px}
figure{margin:0;display:flex;flex-direction:column;gap:6px}
.shot{position:relative;background:#000;border:1px solid var(--line);border-radius:4px;
 overflow:hidden;aspect-ratio:2/3;cursor:zoom-in}
.shot img{width:100%;height:100%;object-fit:cover;display:block}
.shot .z{position:absolute;right:6px;bottom:6px;font-family:var(--mono);font-size:9.5px;
 color:#fff;background:rgba(0,0,0,.6);padding:3px 7px;border-radius:3px;opacity:0;transition:.15s}
.shot:hover .z,.shot:focus-visible .z{opacity:1}
figcaption{font-family:var(--mono);font-size:10px;color:var(--dim);overflow:hidden;
 text-overflow:ellipsis;white-space:nowrap}
.lb{position:fixed;inset:0;background:#0b0b0b;z-index:70;display:none;flex-direction:column;
 align-items:center;justify-content:center;gap:14px;padding:20px}
.lb.on{display:flex}
.lb img{max-width:100%;max-height:calc(100vh - 110px);object-fit:contain;border-radius:4px}
.lb .meta{display:flex;gap:16px;align-items:center;font-family:var(--mono);font-size:12px;
 color:var(--muted);flex-wrap:wrap;justify-content:center}
.browser{max-width:640px;margin:0 auto;background:var(--ground);border:1px solid var(--line-hi);
 border-radius:12px;overflow:hidden}
.bhead{padding:15px 18px;background:var(--panel);border-bottom:1px solid var(--line)}
.bhead h2{margin:0 0 8px;font-size:16px}
.bpath{font-family:var(--mono);font-size:12px;color:var(--muted);word-break:break-all}
.blist{max-height:52vh;overflow-y:auto;padding:8px}
.bitem{display:flex;align-items:center;gap:9px;width:100%;padding:8px 10px;background:none;
 border:1px solid transparent;border-radius:5px;text-align:left;font-size:13.5px;font-weight:400}
.bitem:hover{background:var(--panel-2)}
.bfoot{display:flex;gap:10px;align-items:center;padding:13px 18px;background:var(--panel);
 border-top:1px solid var(--line);flex-wrap:wrap}
.bnew{display:flex;gap:8px;align-items:center;padding:10px 18px;background:var(--panel-2);
 border-top:1px solid var(--line)}
.bnew[hidden]{display:none}
.bnew input{flex:1;min-width:0;font:inherit;font-family:var(--mono);font-size:12.5px;background:var(--ground);
 color:inherit;border:1px solid var(--line);border-radius:6px;padding:7px 9px}
.bnew input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.bfoot .cnt{font-family:var(--mono);font-size:11.5px;color:var(--muted);flex:1}
.empty{color:var(--dim);font-family:var(--mono);font-size:12.5px;text-align:center;padding:20px 0}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{font-family:var(--mono);font-size:9.5px;letter-spacing:.11em;text-transform:uppercase;
 color:var(--dim);text-align:left;font-weight:500;padding:0 10px 8px 0;border-bottom:1px solid var(--line)}
td{padding:9px 10px 9px 0;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
td.mono{font-family:var(--mono);font-size:12.5px}
.toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);background:var(--accent);
 color:var(--accent-ink);font-weight:600;padding:11px 18px;border-radius:7px;opacity:0;
 pointer-events:none;transition:.18s;z-index:90}
.toast.on{opacity:1}
@media(max-width:940px){.wrap{grid-template-columns:1fr}aside{border-left:0;
 border-top:1px solid var(--line);min-height:0}.flow{grid-template-columns:1fr}}
@media(max-width:560px){main{padding:16px}.sheet-body{grid-template-columns:1fr}
 .looks{max-height:140px;border-right:0;border-bottom:1px solid var(--line)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
/* ---- Finish Room specifics ---- */
.pill{display:inline-flex;align-items:center;gap:8px;padding:5px 13px 5px 11px;border-radius:999px;
 background:var(--panel-3);border:1px solid var(--line);color:var(--muted)}
body[data-s=running] .pill{background:var(--live-soft);border-color:var(--live-line);color:var(--accent)}
body[data-s=paused] .pill,body[data-s=stopping] .pill,body[data-s=switching] .pill{background:var(--warn-soft);border-color:var(--warn-line);color:var(--warn)}
body[data-s=error] .pill{background:var(--bad-soft);border-color:var(--bad-line);color:var(--bad)}
body[data-s=paused] .dot,body[data-s=stopping] .dot,body[data-s=switching] .dot{background:var(--warn);animation:none}
.pill .state{color:inherit;letter-spacing:.06em;font-weight:500;white-space:nowrap}
.hero{max-width:880px}
.activity .log{max-height:300px;background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 14px;box-shadow:var(--shadow);font-size:11.5px}
.activity .log:empty::before{content:"Nothing yet.";color:var(--dim)}
.hero .fld{padding:22px 24px}
.hero .fld h3{font-size:22px;letter-spacing:-.015em;margin-top:8px}
.steps{list-style:none;margin:6px 0 0;padding:0;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.steps li{display:flex;gap:12px;align-items:flex-start;background:var(--panel);border:1px solid var(--line);
 border-radius:var(--r);padding:14px 15px;box-shadow:var(--shadow)}
.steps b{flex:none;width:26px;height:26px;border-radius:50%;background:var(--accent-soft);color:var(--accent);
 display:grid;place-items:center;font-family:var(--mono);font-size:12.5px}
.steps h4{margin:1px 0 3px;font-size:14px}
.steps p{margin:0;font-size:12.5px;color:var(--muted);line-height:1.45}
@media(max-width:720px){.steps{grid-template-columns:1fr}}
@media(max-width:1500px){.wctl .kicker{display:none}}
/*@THEME_POLISH@*/
</style></head><body>

<div class="bar">
  <div class="brand">Finish Room</div>
  <span class="pill" id="pill"><span class="dot" id="dot"></span><span class="state" id="statetext">loading</span></span>
  <span class="chip" id="lookchip" hidden><span class="sw" id="chipsw"></span>
    <b id="chipname"></b></span>
  <div class="spacer"></div>
  <span class="wctl" id="wctl" hidden title="Crop workers">
    <span class="kicker">crop workers</span>
    <button class="tiny" id="wdown" aria-label="fewer workers">&minus;</button>
    <b id="wnow">24</b>
    <button class="tiny" id="wup" aria-label="more workers">+</button>
  </span>
  <button class="quiet" id="cpausebtn" hidden>Pause cropping</button>
  <button class="quiet" id="pausebtn" hidden>Pause grading</button>
  <button class="quiet" id="changebtn" hidden>Change folder</button>
  <button class="quiet" id="skipbtn" hidden>Skip delivery</button>
  <button class="quiet danger" id="stopbtn" disabled>Stop</button>
  <button class="primary" id="resumebtn" hidden>Resume</button>
  <button class="primary" id="lookbtn" disabled>Change look</button>
  <!--@THEME_TOGGLE@-->
</div>

<div class="wrap">
 <main>
  <section class="setup hero" id="setup">
    <div class="fld">
      <p class="kicker">To begin</p><h3>What do you want to do?</h3>
      <div class="modes" role="radiogroup" aria-label="How to work">
        <label><input type="radio" name="mode" id="m-crop" value="crop"><span><b>Crop only</b>
          <span>Works through a folder. The colours stay as they are.</span></span></label>
        <label><input type="radio" name="mode" id="m-lut" value="lut"><span><b>Crop + LUT</b>
          <span>Works through a folder and applies a look you choose.</span></span></label>
        <label><input type="radio" name="mode" id="m-live" value="live" checked><span><b>Live: crop + LUT</b>
          <span>Watches a folder and finishes photos as they land.</span></span></label>
      </div>
      <p style="margin:6px 0 0;color:var(--muted);font-size:13.5px"><span id="m-hint"></span>
        Check the <b>Settings</b> on the right first: they are applied when you start.</p>
      <div class="row"><span class="val empty" id="watchval">no folder chosen</span>
        <button id="pickwatch">Browse&hellip;</button></div>
      <label class="recrop"><input type="checkbox" id="s-recur"> Include photos in subfolders</label>
      <label class="recrop"><input type="checkbox" id="recrop"> Crop photos again that an earlier run of this folder already cropped</label>
      <span class="hintx">Off: a stopped run carries on where it finished and skips photos already cropped.</span>
    </div>
    <div><button class="primary" id="startbtn" disabled>Start watching</button></div>
    <ol class="steps">
      <li><b>1</b><div><h4>Pick a folder</h4><p>A finished one, or the one your camera is sending photos to.</p></div></li>
      <li><b>2</b><div><h4 id="st2h">Choose a look</h4><p id="st2p">Previewed on your own crops, applied batch by batch.</p></div></li>
      <li><b>3</b><div><h4>Finished photos</h4><p id="st3p"></p></div></li>
    </ol>
  </section>

  <div id="live" style="display:none">
    <div class="notice" id="notice" role="status" hidden><div><b id="nt-t"></b><span id="nt-s"></span></div>
      <button class="primary" id="nt-b"></button></div>
    <div class="flow">
      <section class="stage active">
        <p class="kicker" id="st1">Stage 1 · continuous</p><h3>Crop</h3>
        <div class="sub" id="w1">—</div>
        <div class="nums">
          <div class="num"><div class="v" id="n-seen">0</div><div class="l" id="l-seen">arrived</div></div>
          <div class="num"><div class="v" id="n-crop">0</div><div class="l">cropped</div></div>
          <div class="num"><div class="v" id="n-q">0</div><div class="l">queued</div></div>
        </div>
        <div class="meter" id="pmeter" hidden><div class="top"><span>photos in this folder</span><span id="plab"></span></div>
          <div class="track"><div class="fill" id="pfill" style="width:0"></div></div></div>
        <div class="meter"><div class="top"><span>next batch</span><span id="qlab">0 / 100</span></div>
          <div class="track"><div class="fill" id="qfill" style="width:0"></div></div></div>
      </section>
      <div class="arrow"><span>▸</span><span class="cnt" id="bs">100</span><span>▸</span></div>
      <section class="stage" id="gstage">
        <p class="kicker">Stage 2 · per batch</p><h3 id="st2">Grade</h3>
        <div class="sub" id="gsub">idle</div>
        <div class="nums">
          <div class="num"><div class="v" id="n-b">0</div><div class="l">batches</div></div>
          <div class="num"><div class="v" id="n-d">0</div><div class="l">delivered</div></div>
        </div>
      </section>
    </div>
    <p class="kicker" style="margin-bottom:10px">Folders</p>
    <table><tbody>
      <tr><td style="width:110px" id="l-watch">Monitoring</td><td class="mono" id="t-watch">—</td></tr>
      <tr><td>Retouched</td><td class="mono" id="t-out">—</td></tr>
    </tbody></table>
    <div class="activity"><p class="kicker" style="margin:22px 0 9px">Activity</p><div class="log" id="log"></div></div>
  </div>
 </main>

 <aside>
  <div><p class="kicker" style="margin-bottom:9px">Settings</p>
    <div class="card cs" id="cs">
      <p class="kicker grp">Which runners</p>
      <label class="num"><span>Sharpness at least</span>
        <input type="number" id="s-sharp" min="0" max="5000" step="10"></label>
      <span class="hintx">Higher is stricter. 0 turns the check off.</span>
      <label class="num"><span>Runner height at least (% of photo)</span>
        <input type="number" id="s-height" min="1" max="90" step="1"></label>
      <span class="hintx" id="s-heighthint">Smaller runners are skipped.</span>
      <label class="num"><span>Distance from the edge (%)</span>
        <input type="number" id="s-zone" min="0" max="40" step="1"></label>
      <span class="hintx">Runners closer to the photo&rsquo;s edge are skipped.</span>
      <label class="num"><span>Premium score at least</span>
        <input type="number" id="s-score" min="40" max="100" step="1"></label>
      <span class="hintx">Overall quality, 0 to 100. Higher gives fewer, better crops.</span>
      <label><input type="checkbox" id="s-cut"> Skip runners cut off by the photo&rsquo;s edge</label>
      <label><input type="checkbox" id="s-good"> Also keep Good crops</label>
      <span class="hintx" id="s-goodhint">Off: only Premium crops are saved at all.</span>
      <p class="kicker grp">Finished photos</p>
      <label class="num"><span>Image height (px)</span>
        <input type="number" id="s-px" min="1000" max="8000" step="100"></label>
      <label class="num"><span>Sharpening</span>
        <select id="s-sharpen"><option value="none">None</option><option value="light">Light</option>
          <option value="medium">Medium</option><option value="strong">Strong</option></select></label>
      <label class="num"><span>Look strength (%)</span>
        <input type="number" id="s-lut" min="0" max="100" step="5"></label>
      <label class="num"><span>JPEG quality</span>
        <input type="number" id="s-jpeg" min="60" max="100" step="1"></label>
      <label class="num"><span>Photos per folder</span>
        <input type="number" id="s-batch" min="1" max="5000" step="10"></label>
      <span class="hintx">Live only. The other two save everything in one folder.</span>
      <details><summary>Advanced</summary><div>
        <label class="num"><span>Detection confidence (%)</span>
          <input type="number" id="s-conf" min="5" max="95" step="1"></label>
        <span class="hintx">Lower finds more people, and more mistakes.</span>
        <label><input type="checkbox" id="s-fence"> Skip runners behind a fence</label>
        <label><input type="checkbox" id="s-pre"> Skip dark or soft photos unread</label>
        <span class="hintx">Leave off for night photos with flash.</span>
        <label><input type="checkbox" id="s-del"> Delete each native-size crop once delivered</label>
      </div></details>
      <div class="cs-foot"><button class="primary" id="s-apply">Apply</button>
        <span class="hintx" id="s-state">applies to the next photo</span></div>
    </div></div>
  <div><p class="kicker" style="margin-bottom:9px">Applied look</p>
    <div class="card look"><img class="look-img" id="side-img" alt="" style="display:none">
      <div class="look-body"><h3 id="side-name">None yet</h3>
        <div class="f" id="side-file">pick one when the first batch lands</div></div></div></div>
  <div><p class="kicker" style="margin-bottom:9px">Throughput</p>
    <div class="card">
      <div class="rate"><span>elapsed</span><b id="r-el">—</b></div>
      <div class="rate"><span>crop rate</span><b id="r-cr">—</b></div>
      <div class="rate"><span>premium/photo</span><b id="r-y">—</b></div>
      <div class="rate"><span>queue</span><b id="r-dr">—</b></div>
      <div class="rate" id="r-skrow" hidden><span>already cropped</span><b id="r-sk">0</b></div>
      <div class="rate"><span>worker time / photo</span><b id="r-tp">—</b></div>
      <div class="rate" id="r-sxrow" hidden><span>skipped early</span><b id="r-sx" title="candidates dropped without the fence check or scoring, because they could not have been saved">0</b></div>
      <div class="rate"><span>delivery note</span><b id="r-mf">not set</b></div>
    </div></div>
 </aside>
</div>

<div class="scrim" id="browse"><div class="browser">
  <div class="bhead"><h2 id="btitle">Choose a folder</h2><div class="bpath" id="bpath">—</div></div>
  <div class="blist" id="blist"></div>
  <div class="bnew" id="bnew" hidden>
    <input id="bnewname" type="text" placeholder="New folder name" autocomplete="off" maxlength="100">
    <button class="primary" id="bnewgo">Create</button>
    <button class="quiet" id="bnewcancel">Cancel</button></div>
  <div class="bfoot"><button class="quiet" id="bnewbtn">New folder&hellip;</button>
    <span class="cnt" id="bcnt"></span>
    <button class="quiet" id="bcancel">Cancel</button>
    <button class="primary" id="buse">Use this folder</button></div>
</div></div>

<div class="scrim" id="picker"><div class="sheet">
  <div class="sheet-head"><h2 id="ptitle">Crops are coming in</h2>
    <span class="keep"><span class="dot on"></span><span id="keep">Cropping continues</span></span>
    <button class="quiet" id="pcancel">Later</button></div>
  <div class="dest" id="destrow">
    <span class="kicker" style="flex:none">Save to</span>
    <span class="val empty" id="destval">no folder chosen</span>
    <button id="pickdest">Browse&hellip;</button>
  </div>
  <div class="dest" id="noterow">
    <span class="kicker" style="flex:none">Delivery note</span>
    <span class="val empty" id="noteval">choose a folder</span>
    <button id="picknote">Browse&hellip;</button>
    <input id="notename" type="text" placeholder="delivery.txt" autocomplete="off"
           spellcheck="false" aria-label="Delivery note filename">
  </div>
  <div class="dest job" id="jobrow">
    <span class="kicker" style="flex:none">Spot</span>
    <input id="jobspot" type="text" placeholder="e.g. finish" autocomplete="off"
           spellcheck="false" aria-label="Spot name, also used for the folder names">
    <span class="hintx" id="namehint">names the folders</span>
    <span class="kicker ordr" style="flex:none">Order no.</span>
    <input class="ordr" id="joborder" type="text" placeholder="e.g. 19887" autocomplete="off"
           aria-label="Order number">
    <span class="kicker ordr" style="flex:none">Description</span>
    <input class="ordr" id="jobdesc" type="text" placeholder="e.g. 10k men, wet conditions"
           autocomplete="off" aria-label="Description">
  </div>
  <div class="dest" id="plainrow" hidden><span style="flex:1;color:var(--muted);font-size:13.5px">Saved in one
    folder at the size and sharpening from the Settings, without a look or a delivery note.</span>
    <button class="primary" id="plainapply">Save the crops here</button></div>
  <div class="sheet-body">
    <div class="looks" id="looks"></div>
    <div class="pv">
      <div class="pv-head"><div><h3 id="pvname">—</h3></div>
        <div class="pv-actions"><button class="primary" id="apply">Use this look &amp; start delivering</button></div></div>
      <div class="tiles" id="tiles"></div>
      <p class="empty" id="nocrops" style="display:none">
        No crops yet — previews appear once Stage 1 has cut some.</p>
    </div>
  </div>
</div></div>

<div class="lb" id="lb"><img id="lbimg" alt="">
  <div class="meta"><span id="lbcap"></span><button class="quiet" id="lbclose">Close</button></div></div>
<div class="toast" id="toast"></div>

<script>
/*@THEME_JS@*/
const $=id=>document.getElementById(id);
let ST={}, LOOKS=[], sel=null, target=null, bpath='', openedAt=0, DEST='', NOTEDIR='', asked=false, GRADING=true;
const j=(u,o)=>fetch(u,o).then(r=>r.json());
function toast(m){const t=$('toast');t.textContent=m;t.classList.add('on');
  clearTimeout(t._t);t._t=setTimeout(()=>t.classList.remove('on'),3200);}

/* ---- folder browser ---- */
function openBrowse(which){target=which;
  $('btitle').textContent = which==='change' ? 'Switch to a different folder'
    : which==='watch' ? 'Folder with the photos'
    : which==='note' ? 'Where should the delivery note be written?'
    : 'Where should the finished photos go?';
  $('buse').textContent = which==='change' ? 'Switch to this folder' : 'Use this folder';
  $('browse').classList.add('on');
  nav((which==='watch'||which==='change') ? (ST.watch||'')
      : which==='note' ? (NOTEDIR||DEST||ST.out||'') : (DEST||ST.out||''));}
function nav(p){ j('/api/browse?path='+encodeURIComponent(p)).then(d=>{
  bpath=d.path; closeNew(); $('bpath').textContent=d.path||'This PC';
  $('bcnt').textContent = d.path ? (d.images+' JPEG'+(d.images===1?'':'s')+' here') : '';
  const L=$('blist'); L.innerHTML='';
  if(d.parent!==null&&d.path){const b=document.createElement('button');b.className='bitem';
    b.textContent='↰  ..';b.onclick=()=>nav(d.parent);L.appendChild(b);}
  if(!d.dirs.length){const e=document.createElement('div');e.className='empty';
    e.textContent='no subfolders';L.appendChild(e);}
  d.dirs.forEach(n=>{const b=document.createElement('button');b.className='bitem';
    b.textContent='▸  '+n;
    b.onclick=()=>nav(d.path?(d.path.replace(/[\\/]+$/,'')+'\\'+n):n);L.appendChild(b);});
});}
/* ---- new folder, from inside the browser ---- */
function closeNew(){ $('bnew').hidden=true; $('bnewname').value=''; }
$('bnewbtn').onclick=()=>{
  if(!bpath){ toast('Open a drive or folder first (click D:\\ or a folder), then create the new folder inside it'); return; }
  $('bnew').hidden=false; $('bnewname').focus(); };
$('bnewcancel').onclick=closeNew;
function makeFolder(){
  const name=$('bnewname').value;
  j('/api/mkdir',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({parent:bpath,name:name})}).then(r=>{
      if(!r.ok){ toast(r.error||'could not create the folder'); $('bnewname').focus(); return; }
      toast(r.existed?'That folder already exists \u2014 opened it':'Created '+r.path);
      nav(r.path); });}
$('bnewgo').onclick=makeFolder;
$('bnewname').addEventListener('keydown',e=>{ if(e.key==='Enter'){e.preventDefault();makeFolder();}
  else if(e.key==='Escape'){e.stopPropagation();closeNew();} });
function spotHint(){
  const v=($('jobspot').value||'').trim().replace(/[^A-Za-z0-9 _.-]/g,'');
  $('namehint').textContent = ST.once
    ? (v ? 'all in one folder: ' + v : 'optional: a subfolder with this name')
    : v ? ('folders and rows: ' + v + '1, ' + v + '2, ' + v + '3\u2026')
    : 'names the folders';}
$('jobspot').addEventListener('input', spotHint);
$('wdown').onclick=()=>bumpWorkers(-4);
$('wup').onclick=()=>bumpWorkers(4);
function bumpWorkers(d){ const n=Math.max(1,Math.min(64,(ST.want_workers||ST.workers||24)+d));
  $('wnow').textContent=n;
  j('/api/workers',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({n:n})}).then(r=>{ if(r.ok) toast('Crop workers → '+r.workers);
    else toast(r.error||'could not change workers');});}
$('pickwatch').onclick=()=>openBrowse('watch');
$('pickdest').onclick=()=>openBrowse('dest');
$('picknote').onclick=()=>openBrowse('note');
$('bcancel').onclick=()=>$('browse').classList.remove('on');
function doChange(p){
  j('/api/change_watch',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({watch:p})}).then(r=>{
      if(!r.ok){toast(r.error||'could not switch folder');return;}
      // A new folder is a new delivery until told otherwise: the setup sheet
      // opens again, pre-filled with the last destination, spot, order and
      // description, and nothing is delivered until it is confirmed.
      ST.watch=p; asked=false; $('picker').classList.remove('on');
      toast('Switching to '+p+' \u2014 finishing the queue first');});}
$('changebtn').onclick=()=>openBrowse('change');
$('buse').onclick=()=>{ if(!bpath){toast('Pick a folder first');return;}
  if(target==='change'){ $('browse').classList.remove('on'); doChange(bpath); return; }
  if(target==='watch'){ST.watch=bpath;$('watchval').textContent=bpath;
    $('watchval').classList.remove('empty'); $('startbtn').disabled=false;}
  else if(target==='note'){NOTEDIR=bpath;$('noteval').textContent=bpath;
    $('noteval').classList.remove('empty');}
  else {DEST=bpath;$('destval').textContent=bpath;$('destval').classList.remove('empty');}
  $('browse').classList.remove('on');};

/* ---- crop settings ---- */
let CS_INIT=false;
const NUMS={safe_zone_percent:'s-zone',premium_score:'s-score',target_height:'s-px',jpeg_quality:'s-jpeg',
  sharpening:'s-sharpen',lut_strength_pct:'s-lut',batch_size:'s-batch',conf_pct:'s-conf'};
const CHECKS={pre_check:'s-pre',reject_fence:'s-fence',recursive:'s-recur'};
function fillSettings(c){ if(!c||c.premium_min_sharpness===undefined) return;
  $('s-good').checked=!!c.keep_good; $('s-del').checked=!!c.delete_after; $('s-cut').checked=!!c.skip_cut_off;
  $('s-sharp').value=c.premium_min_sharpness; $('s-height').value=c.min_height_pct;
  $('s-heighthint').textContent='Smaller runners are skipped (never under '+c.min_box_height_px+' px tall).';
  for(const k in NUMS) if(c[k]!==undefined) $(NUMS[k]).value=c[k];
  for(const k in CHECKS) if(c[k]!==undefined) $(CHECKS[k]).checked=!!c[k];
  goodHint(); }
$('cs').addEventListener('input',()=>{ $('s-state').textContent='changed \u2014 not applied yet'; });
function goodHint(){ $('s-goodhint').textContent = $('s-good').checked
  ? 'On: Good crops are saved to B_Good in the work folder, not delivered.'
  : 'Off: only Premium crops are saved at all.'; }
$('s-good').addEventListener('change',goodHint);
function applySettings(){
  const x={}; for(const k in NUMS) x[k]=$(NUMS[k]).value;
  for(const k in CHECKS) x[k]=$(CHECKS[k]).checked;
  return j('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({...x,keep_good:$('s-good').checked,delete_after:$('s-del').checked,skip_cut_off:$('s-cut').checked,
      premium_min_sharpness:$('s-sharp').value,min_height_pct:$('s-height').value})}).then(r=>{
    if(!r.ok){ toast(r.error||'could not apply the settings'); return false; }
    fillSettings(r.settings);
    $('s-state').textContent = r.saved ? 'applied and saved' : 'applied (could not be saved to the file)';
    return true; });}
$('s-apply').onclick=()=>{ applySettings().then(ok=>{ if(ok) toast('Settings applied'); }); };

/* ---- folder or live ---- */
const mode=()=>$('m-crop').checked?'crop':$('m-lut').checked?'lut':'live', isOnce=()=>mode()!=='live';
function modeChanged(){ const m=mode();
  $('startbtn').textContent=isOnce()?'Start':'Start watching';
  $('m-hint').textContent=m==='crop'?'Once the first crops appear I\u2019ll ask where to save them.'
    :'Once the first crops appear I\u2019ll ask which look to apply and where to save the finished photos.';
  $('st2h').textContent=m==='crop'?'Choose where to save':'Choose a look';
  $('st2p').textContent=m==='crop'?'Asked once, while the cropping carries on.':'Previewed on your own crops, applied batch by batch.';
  $('st3p').textContent=m==='live'?'In numbered folders with a fixed number of photos each.':'All in one folder.';
  try{localStorage.setItem('tr-mode',m);}catch(e){} }
try{ const m=localStorage.getItem('tr-mode'); if(m==='crop'||m==='lut') $('m-'+m).checked=true; }catch(e){}
['crop','lut','live'].forEach(m=>{ $('m-'+m).onchange=modeChanged; }); modeChanged();
let NEWJOB=false;                       // back on the start screen after a finished run
function newJob(){ NEWJOB=true; asked=false; DEST=''; $('recrop').checked=false;
  $('live').style.display='none'; $('setup').style.display=''; $('startbtn').disabled=!ST.watch;
  if(ST.watch){ $('watchval').textContent=ST.watch; $('watchval').classList.remove('empty'); } }

/* ---- start / stop ---- */
$('startbtn').onclick=()=>{ $('startbtn').disabled=true;
  applySettings().then(ok=>{
    if(!ok){ $('startbtn').disabled=false; return; }
    j('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({watch:ST.watch,recrop:$('recrop').checked,once:isOnce(),grade:mode()!=='crop'})}).then(r=>{
        if(r.ok){ NEWJOB=false; asked=false; sel=null; }
        if(!r.ok){toast(r.error||'could not start');$('startbtn').disabled=false;}
        else toast((isOnce()?'Working through ':'Watching ')+ST.watch);});});};
$('stopbtn').onclick=()=>{ $('stopbtn').disabled=true;
  j('/api/stop',{method:'POST'}).then(()=>toast('Stopping \u2014 finishing the photos already being cropped')); };
$('skipbtn').onclick=()=>{ j('/api/skip_delivery',{method:'POST'}).then(r=>{
  toast(r.ok?'Not waiting for delivery \u2014 queued crops stay in the work folder':(r.error||'could not skip')); }); };
$('resumebtn').onclick=()=>{ $('resumebtn').disabled=true;
  j('/api/resume',{method:'POST'}).then(r=>{ $('resumebtn').disabled=false;
    toast(r.ok?(r.restored?'Resumed where it stopped':'Resumed \u2014 choose the look and destination when crops appear'):(r.error||'could not resume')); }); };
let CROPPING=true;
$('cpausebtn').onclick=()=>{ const turnOn=!CROPPING;
  j('/api/cropping',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({on:turnOn})}).then(r=>{
      if(r.ok) toast(turnOn?'Cropping resumed':'Cropping paused \u2014 photos already being cropped finish; nothing is lost');
      else toast(r.error||'could not change cropping'); }); };
$('pausebtn').onclick=()=>{ const turnOn = !GRADING;
  j('/api/grading',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({on:turnOn})}).then(r=>{
      if(r.ok) toast(turnOn?'Grading resumed':'Grading paused — cropping continues');
      else toast(r.error||'could not change grading');});};

/* ---- look picker ---- */
function openPicker(){ openedAt=ST.cropped||0; $('picker').classList.add('on');
  if(ST.grade===false) return;               // crops only: just the destination
  buildLooks(); showLook(sel||LOOKS[0]);
  // Re-draw the samples across everything cropped so far, then repaint. Keeps
  // the four crops representative of the whole batch rather than of whatever
  // existed when the picker was first used.
  j('/api/resample',{method:'POST'}).then(r=>{ if(r&&r.ok){
    const bust='&v='+Date.now();
    [...$('looks').children].forEach((b,i)=>{
      b.querySelector('img').src='/api/tile?size=rail&lut='+
        encodeURIComponent(LOOKS[i])+'&i=0'+bust;});
    showLook(sel, bust);
  }}).catch(()=>{});}
$('lookbtn').onclick=openPicker;
$('pcancel').onclick=()=>$('picker').classList.remove('on');

const NONE='__none__', lookName=n=>n===NONE?'No look':n.replace(/\.cube$/,'');
const inUse=()=>ST.look||(ST.asked?NONE:null);
function buildLooks(){ const L=$('looks'); if(L.dataset.n==String(LOOKS.length))return;
  L.dataset.n=String(LOOKS.length); L.innerHTML='';
  LOOKS.forEach(n=>{const b=document.createElement('button');b.className='lb2';
    b.innerHTML='<img alt="" loading="lazy" src="/api/tile?size=rail&lut='+
      encodeURIComponent(n)+'&i=0"><span class="nm"></span><span class="cur"></span>';
    b.querySelector('.nm').textContent=lookName(n);
    b.onclick=()=>showLook(n); L.appendChild(b);});}

function showLook(n, bust){ sel=n; bust=bust||'';
  [...$('looks').children].forEach((b,i)=>{b.setAttribute('aria-current',LOOKS[i]===n);
    b.querySelector('.cur').textContent=(LOOKS[i]===inUse())?'in use':'';});
  $('pvname').textContent=lookName(n);
  const T=$('tiles'); T.innerHTML='';
  if(!ST.has_crops){$('nocrops').style.display='block';return;}
  $('nocrops').style.display='none';
  for(let i=0;i<4;i++){const f=document.createElement('figure');
    f.innerHTML='<div class="shot" tabindex="0" role="button"><img alt="Crop '+(i+1)+'" src="/api/tile?lut='+
      encodeURIComponent(n)+'&i='+i+bust+'"><span class="z">Enlarge</span></div><figcaption></figcaption>';
    const im=f.querySelector('img');
    im.onerror=()=>{f.remove();};
    f.querySelector('.shot').onclick=()=>{
      $('lbimg').src='/api/tile?lut='+encodeURIComponent(n)+'&i='+i+'&big=1';
      $('lbcap').textContent=lookName(n);
      $('lb').classList.add('on');};
    T.appendChild(f);}}

$('plainapply').onclick=()=>$('apply').click();
$('apply').onclick=()=>{
  const dest = DEST || ST.out;
  if(!dest){toast('Choose where to save the finished photos first');return;}
  const btn=$('apply'), was=btn.textContent;
  btn.disabled=true; btn.textContent='Applying…';        // no double submits
  j('/api/deliver',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({lut:ST.grade===false?NONE:sel,out:dest,
      spot:($('jobspot').value||''),order:($('joborder').value||''),
      desc:($('jobdesc').value||''),note_dir:NOTEDIR,
      note_name:($('notename').value||'')})}).then(r=>{
      btn.disabled=false; btn.textContent=was;
      if(!r.ok){toast(r.error||'could not start delivering');return;}
      const first=ST.once?(r.prefix||''):(r.prefix||'')+'1';
      toast((ST.grade===false?'Destination':lookName(sel)) + (ST.grade===false?' set':' applied')+' — delivering to ' + r.out + (first?' / ' + first:'')
            + (r.resumed ? '  (' + r.resumed + ' crops resumed)' : ''));
      markInUse(); $('picker').classList.remove('on');});};

function markInUse(){ [...$('looks').children].forEach((b,i)=>{
  b.querySelector('.cur').textContent=(LOOKS[i]===sel)?'in use':'';});}
$('lbclose').onclick=()=>$('lb').classList.remove('on');
$('lb').onclick=e=>{if(e.target===$('lb'))$('lb').classList.remove('on');};
addEventListener('keydown',e=>{if(e.key!=='Escape')return;
  if($('lb').classList.contains('on'))$('lb').classList.remove('on');
  else if($('picker').classList.contains('on'))$('picker').classList.remove('on');
  else if($('browse').classList.contains('on'))$('browse').classList.remove('on');});

/* ---- poll ---- */
const fmt=n=>Number(n||0).toLocaleString('en-US');
let NTACT=null;
$('nt-b').onclick=()=>{ if(NTACT) NTACT(); };
function notice(s,running){ let t='',d='',b='',f=null;
  if(running&&s.needs_setup&&!s.stopping){ t=s.all_cropped?'All photos are cropped. Nothing is delivered yet.':'Crops are ready to deliver.';
    d=s.grade?'Choose a look and where to save the finished photos.':'Choose where to save the crops.'; b='Choose'; f=openPicker; }
  else if(s.completed&&!s.switching){ t='Finished.';
    d=!s.seen?'There are no JPEG photos in this folder.'
      :!s.cropped_run&&!s.delivered?'Every photo here was already cropped by an earlier run.'
      :fmt(s.cropped_run)+' photos cropped, '+fmt(s.delivered)+' crops delivered'+(s.out?' to '+s.out:'')+'.'
        +(s.failed?' '+fmt(s.failed)+' could not be delivered (see _failed).':'');
    b='New job'; f=newJob; }
  $('notice').hidden=!t; $('nt-t').textContent=t; $('nt-s').textContent=d; $('nt-b').textContent=b; NTACT=f; }
function tick(){ j('/api/state').then(s=>{ ST=Object.assign({},s,{watch:ST.watch||s.watch,out:ST.out||s.out});
  LOOKS=(s.luts||[]).concat(NONE);
  if(!CS_INIT&&s.settings&&s.settings.premium_min_sharpness!==undefined){ fillSettings(s.settings); CS_INIT=true; }
  const running=s.status==='running';
  $('dot').className='dot'+(running?' on':(s.status==='error'?' err':''));
  $('statetext').textContent = s.switching ? 'switching folder'
                             : s.stopping ? ('stopping \u00b7 '+(s.in_flight||0)+' in progress \u00b7 '+(s.queued||0)+' queued')
                             : (running&&s.cropping_on===false) ? 'cropping paused'
                             : (running&&s.all_cropped) ? (s.needs_setup?'waiting for you':s.grading_on===false?'delivery paused':'delivering')
                             : s.completed ? 'finished'
                             : s.status==='loading'?'loading model':s.status;
  document.body.dataset.s = s.switching ? 'switching' : s.stopping ? 'stopping'
    : (running&&s.cropping_on===false) ? 'paused' : (s.status||'ready');
  $('stopbtn').disabled=!running||!!s.switching||!!s.stopping;
  $('skipbtn').hidden=!(s.stopping&&(s.queued||0)>0);
  $('resumebtn').hidden=!(s.status==='stopped'&&!s.switching&&s.watch);
  $('resumebtn').textContent=s.completed?'Check for new photos':'Resume'; $('lookbtn').disabled=!running;
  $('changebtn').hidden = !((running||s.status==='stopped') && !s.switching);
  if(running) NEWJOB=false;
  if((running||s.status==='stopped')&&!NEWJOB){$('setup').style.display='none';$('live').style.display='block';}
  $('n-seen').textContent=fmt(s.seen); $('n-crop').textContent=fmt(s.cropped);
  $('n-q').textContent=fmt(s.queued); $('n-b').textContent=fmt(s.batches);
  $('n-d').textContent=fmt(s.delivered);
  $('bs').textContent=s.batch_size;
  const q=Math.min(s.batch_size,s.queued);
  $('qlab').textContent=q+' / '+s.batch_size;
  $('qfill').style.width=(q/s.batch_size*100)+'%';
  $('w1').textContent=(s.workers||0)+' crop workers'+(s.crop_processes?' in '+s.crop_processes+' processes':'');
  $('st1').textContent='Stage 1 \u00b7 '+(s.once?'whole folder':'continuous');
  $('l-seen').textContent=s.once?'photos':'arrived'; $('l-watch').textContent=s.once?'Photos':'Monitoring';
  $('pmeter').hidden=!s.once;
  if(s.once){ const left=Math.max(0,s.seen-s.cropped), rate=s.elapsed>5?s.cropped_run/s.elapsed:0;
    const mins=rate?left/rate/60:0;
    $('plab').textContent=fmt(s.cropped)+' / '+fmt(s.seen)
      +(running&&left&&rate?' \u00b7 about '+(mins<1?'1 min':Math.round(mins)+' min')+' left':'');
    $('pfill').style.width=(s.seen?s.cropped/s.seen*100:0)+'%'; }
  notice(s,running);
  $('gsub').textContent = (!GRADING ? 'paused by you — queue still filling'
                        : (s.grading ? 'grading a batch' : 'idle'))
    + (s.failed ? ' · '+s.failed+' crop'+(s.failed===1?'':'s')+' given up (see _failed)' : '');
  $('gstage').classList.toggle('active',!!s.grading);
  $('t-watch').textContent=s.watch||'—'; $('t-out').textContent=s.out||'—';
  const el=s.elapsed||0;
  $('r-el').textContent=el?Math.floor(el/60)+'m '+String(Math.floor(el%60)).padStart(2,'0')+'s':'—';
  $('r-cr').textContent=el&&s.cropped_run?(s.cropped_run/el*60).toFixed(0)+' photos/min':'—';
  $('r-y').textContent=s.cropped_run?((s.delivered+s.queued)/s.cropped_run).toFixed(2):'—';
  $('r-dr').textContent=s.queued>s.batch_size*2?'falling behind':'keeping up';
  const mf=$('r-mf');
  if(mf) mf.textContent = s.manifest
    ? s.manifest_lines+' folder'+(s.manifest_lines===1?'':'s')+' logged'
    : 'not set';
  if(mf && s.grade===false) mf.textContent='off';
  if(mf && s.manifest) mf.title = s.manifest;
  if(document.activeElement !== $('notename') && !$('notename').value && s.note_name
     && s.note_name !== 'delivery.txt') $('notename').value = s.note_name;
  if(!NOTEDIR && s.note_dir){ NOTEDIR = s.note_dir;
    $('noteval').textContent = s.note_dir; $('noteval').classList.remove('empty'); }
  if(!s.look&&s.asked&&s.out){ $('side-name').textContent='No look'; $('side-file').textContent='delivered ungraded';
    $('side-img').style.display='none'; $('side-img').dataset.l=''; }
  if(s.look){$('side-name').textContent=s.look.replace(/\.cube$/,'');
    $('side-file').textContent=s.look;
    const im=$('side-img'); if(s.has_crops){im.style.display='block';
      if(!im.dataset.l||im.dataset.l!==s.look){im.dataset.l=s.look;
        im.src='/api/tile?lut='+encodeURIComponent(s.look)+'&i=1&t='+Date.now();}}}
  const L=$('log'); L.innerHTML=''; (s.log||[]).forEach(m=>{const d=document.createElement('div');
    d.textContent=m; L.appendChild(d);});
  if($('picker').classList.contains('on')){
    const since=Math.max(0,(s.cropped||0)-openedAt);
    $('keep').textContent=s.all_cropped?'All photos are cropped':'Cropping continues — '+since+(since===1?' photo':' photos')+' since you opened this';}
  // always-visible confirmation of the applied look
  const chip=$('lookchip');
  if(s.look){ chip.hidden=false; $('chipname').textContent=s.look.replace(/\.cube$/,'');
    if(s.has_crops){const u="url('/api/tile?size=rail&lut="+encodeURIComponent(s.look)+"&i=0')";
      if($('chipsw').style.backgroundImage!==u) $('chipsw').style.backgroundImage=u;}
  } else chip.hidden=true;
  GRADING = s.grading_on !== false;
  CROPPING = s.cropping_on !== false;
  const cb=$('cpausebtn'); cb.hidden=!running||!!s.stopping||!!s.all_cropped;
  cb.textContent = CROPPING ? 'Pause cropping' : 'Resume cropping';
  cb.style.borderColor = CROPPING ? '' : 'var(--accent)';
  cb.style.color = CROPPING ? '' : 'var(--accent)';
  $('r-skrow').hidden=!(s.known_skipped>0); $('r-sk').textContent=fmt(s.known_skipped||0);
  $('r-tp').textContent = s.avg_photo_ms ? (s.avg_photo_ms>=1000 ? (s.avg_photo_ms/1000).toFixed(2)+' s' : s.avg_photo_ms+' ms') : '—';
  $('r-sxrow').hidden=!(s.skipped_early>0); $('r-sx').textContent=fmt(s.skipped_early||0);
  const pb=$('pausebtn'); pb.hidden=!running||!!s.stopping;
  pb.textContent = GRADING ? 'Pause grading' : 'Resume grading';
  pb.style.borderColor = GRADING ? '' : 'var(--accent)';
  pb.style.color = GRADING ? '' : 'var(--accent)';
  const wc=$('wctl'); wc.hidden=!running||!!s.all_cropped;
  if(running){ const shown=s.want_workers||s.workers;
    if($('wnow').textContent!=String(shown)) $('wnow').textContent=shown;
    $('wnow').style.color = (s.workers===s.want_workers)?'':'var(--accent)';}
  const plain=s.grade===false;
  document.querySelector('.sheet-body').hidden=plain; $('noterow').hidden=plain; $('plainrow').hidden=!plain;
  document.querySelectorAll('#jobrow .ordr').forEach(e=>{e.hidden=plain;});
  $('ptitle').textContent = plain ? 'Where should the crops go?' : s.out ? 'Change the look' : 'Crops are coming in';
  $('apply').textContent = s.out ? 'Apply from next batch'
                                 : 'Use this look & start delivering';
  $('plainapply').textContent = s.out ? 'Apply from next batch' : 'Save the crops here';
  $('lookbtn').textContent = plain ? 'Change destination' : 'Change look';
  $('st2').textContent = plain ? 'Finish' : 'Grade';
  $('pausebtn').title = plain ? 'Holds stage 2' : '';
  // Destination and folder name stay editable for the whole run: a name set
  // only in the first seconds could never be corrected afterwards.
  if(!DEST && !s.out && s.last_out) DEST = s.last_out;   // offered again after a folder switch
  const shown = DEST || s.out || '';
  $('destval').textContent = shown || 'no folder chosen';
  $('destval').classList.toggle('empty', !shown);
  ['spot','order','desc'].forEach(k=>{
    const el=$('job'+k);
    if(document.activeElement!==el && s.job && s.job[k] && !el.value) el.value=s.job[k];});
  if(document.activeElement !== $('jobspot')) spotHint();
  // Ask once, as soon as there are crops to judge a look on.
  if(s.needs_setup && !asked && !$('picker').classList.contains('on')){
    asked=true; openPicker();}
  if(s.out) asked=true;
}).catch(()=>{}).finally(()=>setTimeout(tick,1000));}
tick();
</script></body></html>
"""
PAGE = theme.apply(PAGE)



class Handler(BaseHTTPRequestHandler):
    app: App = None  # type: ignore

    def log_message(self, *a):
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _json(self, obj: Any, code: int = 200):
        self._send(code, "application/json", json.dumps(obj).encode("utf-8"))

    def _body(self) -> Dict[str, Any]:
        try:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif u.path == "/api/state":
            self._json(self.app.state())
        elif u.path == "/api/browse":
            self._json(self.app.browse(unquote(q.get("path", [""])[0])))
        elif u.path == "/api/tile":
            lut = q.get("lut", ["__none__"])[0]
            i = int(q.get("i", ["0"])[0])
            size = q.get("size", ["thumb"])[0]
            if q.get("big", ["0"])[0] == "1":
                size = "big"
            data = self.app.tile(lut, i, size)
            if data is None:
                self._send(404, "text/plain", b"no preview")
            else:
                self._send(200, "image/jpeg", data)
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/start":
            b = self._body()
            self._json(self.app.start(b.get("watch", ""), bool(b.get("recrop")), bool(b.get("once")),
                                      bool(b.get("grade", True))))
        elif u.path == "/api/stop":
            self._json(self.app.stop())
        elif u.path == "/api/cropping":
            self._json(self.app.set_cropping(bool(self._body().get("on", True))))
        elif u.path == "/api/skip_delivery":
            self._json(self.app.skip_delivery())
        elif u.path == "/api/resume":
            self._json(self.app.resume())
        elif u.path == "/api/change_watch":
            self._json(self.app.change_watch(self._body().get("watch", "")))
        elif u.path == "/api/look":
            self._json(self.app.set_look(self._body().get("lut")))
        elif u.path == "/api/deliver":
            b = self._body()
            self._json(self.app.set_delivery(
                b.get("lut"), b.get("out", ""), b.get("name", ""),
                b.get("spot", ""), b.get("order", ""), b.get("desc", ""),
                b.get("note_dir", ""), b.get("note_name", "")))
        elif u.path == "/api/workers":
            self._json(self.app.set_workers(self._body().get("n", 0)))
        elif u.path == "/api/mkdir":
            b = self._body()
            self._json(self.app.make_folder(b.get("parent", ""), b.get("name", "")))
        elif u.path == "/api/settings":
            self._json(self.app.set_settings(self._body()))
        elif u.path == "/api/grading":
            self._json(self.app.set_grading(bool(self._body().get("on", True))))
        elif u.path == "/api/resample":
            self._json(self.app.resample())
        else:
            self._send(404, "text/plain", b"not found")


def main() -> None:
    config = sys.argv[1] if len(sys.argv) > 1 else "settings_merged.example.json"
    app = App(config)
    handler = type("Bound", (Handler,), {"app": app})
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"\n  Finish Room {VERSION} — {url}\n  (Ctrl+C to quit)\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        if app.suite is not None:
            app.suite.stop_processes()


if __name__ == "__main__":
    main()
