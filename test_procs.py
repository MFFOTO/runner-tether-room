# -*- coding: utf-8 -*-
"""Tests for the worker processes. Starts real ones, so it takes about half a minute.

    .venv\\Scripts\\python.exe test_procs.py
"""
import json
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import lut as lutlib
import merged_suite as ms
import procs

fails = 0


def chk(name, ok, info=""):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + name + (f"   {info}" if not ok else ""))


def suite(root):
    """The main process' side without a model: enough for everything tested here."""
    s = ms.MergedSuite.__new__(ms.MergedSuite)
    s.cfg = ms.deep_merge(json.loads(json.dumps(ms.DEFAULT_CONFIG)), ms.MERGED_CONFIG_EXTRA)
    s.cfg["image_quality"].update(target_height=600, jpeg_quality=95)
    s.cfg["merged"]["delete_crops_after_delivery"] = False
    s.config_path = root / "none.json"; s.output_folder = root / "work"; s.rejects_folder = root / "rej"
    s.report_rows = []; s.report_lock = threading.Lock(); s.stats = {}; s.stats_lock = threading.Lock()
    s._faults = {}; s._lut_name = None; s._lut_dense = None; s._lut_dense_name = None
    return s


def main():
    auto = procs.auto_crop_processes
    chk("auto: this kind of laptop gets 3, smaller ones fewer, a CPU backend 1",
        [auto(True, 11.9, 31.3, 32), auto(True, 8, 15.7, 16), auto(True, 4, 15.7, 8), auto(True, 4, 8, 8), auto(False, 0, 64, 32)]
        == [3, 2, 2, 1, 1])

    dense = np.random.default_rng(2).integers(0, 256, (256, 256, 256, 3), dtype=np.uint8)
    img = np.random.default_rng(3).integers(0, 256, (333, 257, 3), dtype=np.uint8)
    chk("the fast look step gives exactly the same pixels",
        np.array_equal(lutlib.apply_packed_bgr(img.copy(), lutlib.pack_dense_bgr(dense)), lutlib.apply_dense_bgr(img, dense)))

    root = Path(tempfile.mkdtemp(prefix="finish_room_"))
    s = suite(root)
    (root / "crops").mkdir()
    rng = np.random.default_rng(1); crops = []
    for i in range(24):
        p = root / "crops" / f"c{i:02d}.jpg"
        cv2.imwrite(str(p), cv2.resize(rng.integers(0, 255, (30, 20, 3), dtype=np.uint8), (400, 600))); crops.append(p)
    lut = root / "red.cube"
    lut.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g*0.5} {b*0.5}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    s.cfg["lut"]["lut_folder"] = str(root)
    s.finish_threads = 8
    s.finish_pool = pool = procs.WorkerPool("finish", 1, s._proc_state, s._from_proc)
    try:
        chk("the finish process starts", pool.wait_ready() == 1)

        # the same bytes as finishing in this process, with and without a look
        for look in (None, "red.cube"):
            s._lut_name = look
            there, here = root / f"p_{look}", root / f"m_{look}"
            done, failed = s.deliver_batch(crops, 1, there)
            s.finish_pool = None
            s.deliver_batch(crops, 1, here)
            s.finish_pool = pool
            chk(f"look {look}: every file identical to finishing in the main process",
                (done, failed) == (24, 0) and all((there / "1" / c.name).read_bytes() == (here / "1" / c.name).read_bytes() for c in crops))
        chk("...and the look really changes the picture",
            (root / "p_None/1/c00.jpg").read_bytes() != (root / "p_red.cube/1/c00.jpg").read_bytes())
        s._lut_name = None

        s.cfg["image_quality"]["target_height"] = 300
        s.deliver_batch(crops[:1], 1, root / "small")
        chk("a changed setting reaches the process with the next crop", cv2.imread(str(root / "small/1/c00.jpg")).shape[0] == 300)

        bad = root / "crops" / "bad.jpg"; bad.write_bytes(b"no")
        done, failed = s.deliver_batch([crops[0], bad], 1, root / "f1")
        chk("a broken crop is reported as unreadable, the rest is delivered", (done, failed) == (1, 1) and s.last_batch_faults == {bad: "unreadable"})
        (root / "blocked").write_text("a file where the folder should be")
        done, failed = s.deliver_batch(crops[:2], 1, root / "blocked")
        chk("a destination that cannot be written is reported as such", (done, failed) == (0, 2) and set(s.last_batch_faults.values()) == {"write"})

        s.cfg["merged"]["delete_crops_after_delivery"] = True
        c = root / "crops" / "gone.jpg"; shutil.copy(crops[0], c)
        s.deliver_batch([c], 1, root / "del")
        chk("the native-size crop is deleted once delivered", not c.exists() and (root / "del/1/gone.jpg").exists())
        s.cfg["merged"]["delete_crops_after_delivery"] = False

        # the process dies in the middle of a batch
        victim = pool.workers[0].proc
        threading.Timer(0.15, victim.kill).start()
        s.cfg["image_quality"]["target_height"] = 3000
        done, failed = s.deliver_batch(crops, 1, root / "crash")
        chk("a process that dies mid-batch is replaced and nothing is lost",
            (done, failed) == (24, 0) and not victim.is_alive() and pool.deaths == 1 and len(list((root / "crash/1").glob("*.jpg"))) == 24,
            (done, failed, pool.deaths))
        s.cfg["image_quality"]["target_height"] = 300

        # given up on: the work is still done, here
        pool.failed = True
        for w in list(pool.workers): w.ready = False
        done, failed = s.deliver_batch(crops[:3], 1, root / "fallback")
        chk("no process left: the main process does it", (done, failed) == (3, 0))
    finally:
        s.finish_pool.close()

    # a crop process, with the real model
    s.cfg["hardware"].update(model_path="yolov8s-pose.pt", use_openvino_cpu=False, prefer_gpu=True, model_thread_lock=True)
    s.cfg["detector"]["imgsz"] = 640; s.cfg["performance"].update(workers=4, batch_size=1, prefetch_batches=2)
    s.cfg["image_quality"]["enable_fsrcnn"] = False
    s.cfg["performance"]["pre_check"] = False; s.cfg["pre_check"] = dict(s.cfg.get("pre_check") or {}, enabled=False)
    s.crop_pool = pool = procs.WorkerPool("crop", 1, s._proc_state, s._from_proc)
    try:
        ok = pool.wait_ready() == 1
        chk("a crop process starts", ok)
        if ok:
            gray, broken = root / "gray.jpg", root / "broken.jpg"
            cv2.imwrite(str(gray), np.full((900, 1200, 3), 90, np.uint8)); broken.write_bytes(b"no")
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(s.process_image, [gray, broken, gray, broken]))
            chk("its report rows and counts arrive here", len(s.report_rows) == 2 and s.stats.get("no_person") == 2 and s.stats.get("errors") == 2,
                (len(s.report_rows), s.stats))
            got = []; s.premium_sink = got.append
            s._from_proc(("premium", "x/y.jpg"))
            chk("a Premium crop it announces reaches the queue", got == [Path("x/y.jpg")])
    finally:
        s.crop_pool.close()
    chk("closing ends the processes", all(not w.proc.is_alive() for w in pool.workers))
    shutil.rmtree(root, ignore_errors=True)
    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
