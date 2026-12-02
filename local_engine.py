"""Offline AI-QC pipeline: downloader threads feed a pool of worker PROCESSES ("agents").

    downloader slots (asyncio, I/O-bound)  ->  form readers / photo analysts (processes, CPU-bound)
                                            ->  row finalizer (remarks.evaluate) -> checkpoint results

* Every agent is a separate spawn-started process (Windows-safe) with OMP_THREAD_LIMIT=1; models are loaded once per agent.
* Per-agent duplex pipes (not shared queues), so a killed/crashed worker can never corrupt another agent's channel.
* A dead or hung worker is detected, respawned, and its row part is retried once; after that the row gets an 'error' part
  and the run carries on. One bad row never kills the run.
* --inline / inline=True runs the same agents as threads inside this process (used by tests and for debugging).

The old async adapters process_pdf / process_photo are kept at the bottom for the --engine claude/legacy code paths.
"""
from __future__ import annotations

import asyncio
import collections
import hashlib
import importlib
import importlib.util
import multiprocessing as mp
import os
import re
import threading
import time
from multiprocessing import connection as mpc
from pathlib import Path

import config as C
import remarks
from common import Unavailable, fetch, image_media_type, num, verdict_label

FORM_DIRS = {"form", "forms", "pdf", "pdfs", "signed", "signed_copy"}
GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
ROW_FIELDS = ("docket_id", "latitude", "longitude", "affected_area_pct", "crop_loss_pct", "total_damage_pct",
              "survey_start_date", "survey_end_date", "crop_name", "pdf_url", "media_urls", "state", "district")


# ============================================================================ sanitising / engines (worker side)
def sanitize(o, depth=0):
    """Make an engine result JSON-safe and small (numpy -> python, drop arrays/images/bytes)."""
    if depth > 4:
        return None
    if o is None or isinstance(o, (bool, int, str)):
        return o
    if isinstance(o, float):
        return None if o != o else o
    if hasattr(o, "item") and getattr(o, "shape", None) == ():
        return sanitize(o.item(), depth)
    if isinstance(o, dict):
        return {str(k): sanitize(v, depth + 1) for k, v in o.items() if not str(k).startswith("_img")}
    if isinstance(o, (list, tuple, set)):
        return [sanitize(v, depth + 1) for v in list(o)[:60]]
    if isinstance(o, Path):
        return str(o)
    return str(o)[:200] if not hasattr(o, "shape") and not hasattr(o, "size") else None


def _fallback_form(path, docket=None):
    """Used until form_reader.py exists: the old generic Tesseract reader mapped to the read_form keys."""
    import local_ocr
    r = local_ocr.extract(path)
    return {"is_proforma3": None, "quality": None, "form_no": None, "po_id": None, "po_id_matches": None,
            "form_area": r.get("form_area"), "form_loss": r.get("form_loss"), "row_area": None, "row_loss": None,
            "total_row_blank": None, "loss_date": r.get("survey_date"),
            "farmer_signed": None, "company_signed": None, "worker_signed": None, "officer_signed": None,
            "officer_stamp_only": False, "overwrite_suspected": False,
            # the generic reader cannot read this handwriting/layout reliably: never report it as confident
            "confidence": min(float(r.get("pdf_confidence") or 0.0), 0.5), "field_conf": {},
            "notes": ["generic OCR fallback (form_reader not installed)"], "engine": "local-ocr"}


def load_engines(spec=None):
    """(read_form, analyse, label). spec='module' provides both (tests); else form_reader/photo_local with fallbacks."""
    if spec:
        m = importlib.import_module(spec)
        return m.read_form, m.analyse, spec
    try:
        from form_reader import read_form
        fl = "form_reader"
    except ImportError:
        read_form, fl = _fallback_form, "generic-ocr"
    import photo_local
    return read_form, photo_local.analyse, f"{fl}+photo_local"


def _accepts_form_image(fn):
    import inspect
    try:
        ps = inspect.signature(fn).parameters
        return "form_image" in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())
    except (TypeError, ValueError):
        return False


def _run_task(task, form_fn, photo_fn, photo_takes_form):
    if task["kind"] == "form":
        res = form_fn(task["paths"][0], docket=task.get("docket"))
    else:
        row = task["row"]
        fi = None
        if photo_takes_form and task.get("form_path") and not str(task["form_path"]).lower().endswith(".pdf"):
            try:
                from PIL import Image
                fi = Image.open(task["form_path"])
                fi.thumbnail((1000, 1000))
                fi = fi.convert("RGB")
            except Exception:
                fi = None
        res = photo_fn(task["paths"], row, form_image=fi) if photo_takes_form else photo_fn(task["paths"], row)
    res = sanitize(res if isinstance(res, dict) else {"value": res})
    res.setdefault("_state", "ok")
    return res


def _worker_main(name, role, conn, engine_spec):
    try:  # Ctrl-C is handled by the coordinator; agents must not die with a traceback
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    try:
        form_fn, photo_fn, label = load_engines(engine_spec)
        takes = _accepts_form_image(photo_fn)
        if not engine_spec:
            for mod in ("form_reader", "photo_local", "digits"):
                try:
                    w = getattr(importlib.import_module(mod), "warmup", None)
                    if callable(w):
                        w()
                except Exception:
                    pass
        conn.send(("ready", os.getpid(), label))
    except BaseException as e:  # noqa
        try:
            conn.send(("fatal", f"{type(e).__name__}: {e}"[:300]))
        finally:
            return
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            return
        if task is None:
            return
        t = time.time()
        try:
            res = _run_task(task, form_fn, photo_fn, takes)
        except Exception as e:  # one bad row must never kill the agent
            res = {"_state": "error", "_error": f"{type(e).__name__}: {e}"[:200]}
        try:
            conn.send(("done", task["id"], res, time.time() - t))
        except (OSError, ValueError):
            return


# ============================================================================ media classification
def classify_local(files, docket, pdf_url=None):
    """Split a docket's local files into (form_paths, photo_paths).

    form = any PDF; an image whose name is exactly the docket id, lives in a forms/pdf folder, or whose GUID is in the
    row's signed-form URL. Everything else is a photo.
    """
    guids = {g.lower() for g in GUID.findall(str(pdf_url or ""))}
    forms, photos = [], []
    for p in files.get("pdfs", []):
        forms.append(p)
    for p in files.get("images", []):
        p = Path(p)
        if p.stem == str(docket) or p.parent.name.lower() in FORM_DIRS or any(g.lower() in guids for g in GUID.findall(p.name)):
            forms.append(p)
        else:
            photos.append(p)
    forms.sort(key=lambda p: (p.suffix.lower() != ".pdf", str(p)))
    return forms, sorted(photos, key=str)


def _sniff_ext(path):
    try:
        b = Path(path).read_bytes()[:12]
    except OSError:
        return ""
    if b[:4] == b"%PDF":
        return ".pdf"
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:4] == b"RIFF":
        return ".webp"
    return ""


def _with_ext(path):
    """cache files are hash-named; give them a real extension (engines dispatch on it)."""
    path = Path(path)
    if path.suffix:
        return path
    ext = _sniff_ext(path)
    if not ext:
        return path
    dst = path.with_name(path.name + ext)
    if not dst.exists():
        try:
            os.link(path, dst)
        except OSError:
            try:
                import shutil
                shutil.copyfile(path, dst)
            except OSError:
                return path
    return dst


# ============================================================================ the runner
def _free_ram_mb():
    """available physical memory in MB (Windows / Linux); a huge number when it cannot be read"""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 2 ** 20
        else:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024
    except Exception:
        pass
    return 1e9


def _cpu_times():
    """(idle, total) CPU time counters for the whole machine (Windows / Linux), or None"""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None
            v = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime
            return v(idle), v(kern) + v(user)              # kernel time includes idle time on Windows
        with open("/proc/stat") as fh:
            p = [int(x) for x in fh.readline().split()[1:]]
        return p[3] + (p[4] if len(p) > 4 else 0), sum(p)
    except Exception:
        return None


class _Worker:
    def __init__(self, name, role, label):
        self.name, self.role, self.label = name, role, label
        self.proc = self.conn = None
        self.state = "starting"
        self.task = None
        self.t_dispatch = 0.0
        self.respawns = 0
        self.revive_at = 0.0        # a dead agent is started again at this time (0 = not scheduled)
        self.extra = False          # added by the autoscaler (removed again when idle)
        self.t_idle = time.time()


class LocalRunner:
    def __init__(self, rows, keys, todo, ck, kinds, local_map, ctx, *, agents=4, downloaders=None, rate=5.0,
                 engine_module=None, inline=False, progress=None, task_timeout=180.0, pause_file=None,
                 cache_dirs=None, max_inflight=None, on_row=None, discard_media=False, readers=None, analysts=None,
                 autoscale=True, max_agents=None):
        self.rows, self.keys, self.todo, self.ck = rows, keys, list(todo), ck
        self.kinds = set(kinds)
        self.local_map = local_map or {}
        self.ctx = ctx                      # dict of lists aligned to rows: gps, dflags, risk
        self.readers, self.analysts = readers, analysts
        if readers or analysts:
            agents = int(readers or 0) + int(analysts or 0)
        self.n_agents = max(1, int(agents))
        self.n_dl = int(downloaders) if downloaders else max(2, min(12, self.n_agents))
        self.rate = float(rate)
        self.engine_spec, self.inline = engine_module, inline
        self.prog = progress
        self.task_timeout = task_timeout
        self.pause_file = pause_file
        self.cache = cache_dirs or {"form": C.PDF_CACHE_DIR, "photo": C.PHOTO_CACHE_DIR}
        self.max_inflight = max_inflight or max(8, self.n_agents * 4)
        self.on_row = on_row
        self.discard_media = bool(discard_media)
        self._refs = collections.Counter()   # downloaded cache file -> rows still using it (discard mode)
        self._delq = None                    # background deleter (discard mode), started on first use
        # autoscaler: add reader/analyst agents while work piles up and every agent is busy, remove the extras when idle;
        # pause most downloaders while plenty of downloaded work is already waiting. Off for inline (test/debug) runs.
        self.autoscale = bool(autoscale) and not inline
        # CPU agents: normally up to logical CPUs - 2; while the measured CPU load stays below 80 % the balancer may go further,
        # up to the whole declared team (downloaders + readers + analysts). --max-agents is a hard limit instead.
        self.hard_cap = int(max_agents) if max_agents else None
        self.max_workers = max(self.n_agents, self.hard_cap or min(self.AUTO_ABS_MAX, max(2, (os.cpu_count() or 4) - 2)))
        self._last_death = 0.0
        self.cpu = None               # measured machine CPU load in % (None until the first sample)
        self._cpu_prev = None
        self._cpu_t = 0.0
        self._grow_t = 0.0
        self._last_scale = 0.0
        self._dl_paused = set()
        self._avg = {"form": 4.0, "photo": 1.5}     # running average seconds per job, used to balance roles by work
        self._delthread = None
        self._mv = None
        self.discarded = 0
        self.lock = threading.RLock()
        self.state: dict[int, dict] = {}
        self.pending = {"form": collections.deque(), "photo": collections.deque()}
        self.workers: list[_Worker] = []
        self.stop_evt = threading.Event()
        self.finalized = 0
        self.feeder_done = False
        self._task_id = 0
        self.mpctx = mp.get_context("spawn")
        self.engine_label = engine_module or "?"
        self.errors = 0
        self._loop = None
        self._feed_task = None
        self._sem = None
        self._next_slot = 0.0
        self.t_run0 = time.time()
        self.tl: dict[int, dict] = {}       # per-row timeline (seconds since start) -> output/timeline.csv

    # ------------------------------------------------------------------ timeline (where does each docket wait?)
    def _tl(self, i, key, val=None):
        try:
            d = self.tl.setdefault(i, {})
            d[key] = round(time.time() - self.t_run0, 2) if val is None else val
        except Exception:
            pass

    TL_COLS = ["docket", "dl_start", "dl_end", "mb", "files", "q_form", "s_form", "e_form", "q_photo", "s_photo", "e_photo", "final"]

    def _write_timeline(self):
        """output/timeline.csv: one row per docket with when it was downloaded, queued, read, analysed and finished, plus a
        console summary of the average time spent in each step (so a slow run shows where dockets wait)."""
        if not self.prog or not self.tl:
            return
        try:
            import csv
            path = Path(getattr(self.prog, "path", "output/progress.json")).with_name("timeline.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [dict(self.tl[i], docket=self.rows[i].get("docket_id")) for i in sorted(self.tl)]
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=self.TL_COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)

            def avg(a, b):
                v = [r[b] - r[a] for r in rows if isinstance(r.get(a), (int, float)) and isinstance(r.get(b), (int, float))]
                return (sum(v) / len(v), len(v)) if v else (None, 0)
            parts = [("download", "dl_start", "dl_end"), ("wait for reader", "q_form", "s_form"), ("reading", "s_form", "e_form"),
                     ("wait for analyst", "q_photo", "s_photo"), ("analysing", "s_photo", "e_photo")]
            txt = ", ".join(f"{n} {a:.1f}s" for n, x, y in parts for a, k in [avg(x, y)] if a is not None)
            mb = sum(float(r.get("mb") or 0) for r in rows)
            span = max((r.get("dl_end") or 0) for r in rows)
            print(f"Timeline (avg per docket): {txt}. Downloaded {mb:.0f} MB, last download finished at {span:.0f}s -> {path}")
        except Exception as e:     # diagnostics must never break a run
            try:
                self.prog.error(f"timeline not written: {type(e).__name__}: {e}")
            except Exception:
                pass

    def _pipeline(self):
        if not self.prog or not hasattr(self.prog, "pipeline"):
            return
        with self.lock:
            busy = collections.Counter(w.task["kind"] for w in self.workers if w.state == "busy" and w.task)
            dl = sum(1 for st in self.state.values() if not st.get("prepared"))
            self.prog.pipeline({"downloading": dl, "wait_read": len(self.pending["form"]), "reading": busy.get("form", 0),
                                "wait_photo": len(self.pending["photo"]), "analysing": busy.get("photo", 0),
                                "in_flight": len(self.state), "done": self.finalized})

    # ------------------------------------------------------------------ public
    def run(self):
        if not self.todo:
            return
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        if self.discard_media:
            self._purge_stale_cache()
        self._make_workers()
        feeder = threading.Thread(target=self._feeder_main, name="downloaders", daemon=True)
        feeder.start()
        try:
            self._coordinate()
        finally:
            self.stop_evt.set()
            self._shutdown(feeder)
            self._pipeline()
            self._write_timeline()
            if self.discard_media:  # rows that were in flight when we stopped: do not leave their downloads behind
                with self.lock:
                    left = list(self.state.values())
                for st in left:
                    self._release(st)
            self._flush_deletes()

    def stop(self):
        self.stop_evt.set()

    # ------------------------------------------------------------------ --discard-media (bounded cache)
    def _purge_stale_cache(self, max_age=3600):
        """Only half-written download temp files (`*.part<pid>`) of an earlier killed run are removed - never other cached files."""
        now = time.time()
        for d in self.cache.values():
            try:
                for p in Path(d).glob("*.part*"):
                    if p.is_file() and now - p.stat().st_mtime > max_age:
                        p.unlink()
            except OSError:
                pass

    def _track(self, st, *paths):
        """Remember downloaded cache files of this row (never called for --local-media files)."""
        if not self.discard_media:
            return
        with self.lock:
            for p in {str(x) for x in paths}:
                if p not in st.setdefault("dl", set()):
                    st["dl"].add(p)
                    self._refs[p] += 1

    def _release(self, st):
        """Hand this row's downloaded files to the background deleter once nothing else uses them.

        Deleting used to run right here, on the coordinator thread, and for every file it also globbed the whole photo cache
        folder for the feature sidecar. With a big cache (tens of thousands of files from earlier runs) and antivirus on
        Windows that cost ~2 s per docket, and during that time no agent got new work (queues grew while agents sat idle).
        Now the sidecar name is computed exactly (no folder scan) and the deletes happen on their own thread."""
        with self.lock:
            paths = list(st.get("dl", ()))
            st["dl"] = set()
            gone = []
            for p in paths:
                self._refs[p] -= 1
                if self._refs[p] <= 0:
                    del self._refs[p]
                    gone.append(p)
        if not gone:
            return
        if self._delq is None:
            import queue
            self._delq = queue.Queue()
            self._delthread = threading.Thread(target=self._deleter, name="media-deleter", daemon=True)
            self._delthread.start()
        self._delq.put(gone)

    def _deleter(self):
        while True:
            gone = self._delq.get()
            try:
                if gone is None:
                    return
                self._delete_files(gone)
            finally:
                self._delq.task_done()

    def _flush_deletes(self):
        """wait until queued deletes are done (end of run), never more than ~30 s"""
        if self._delq is None:
            return
        t = time.time()
        while self._delq.unfinished_tasks and time.time() - t < 30:
            time.sleep(0.05)

    def _delete_files(self, gone):
        """Only files inside the cache dirs are ever removed (plus the photo analyser's sidecar for that exact file)."""
        roots = [Path(d).resolve() for d in self.cache.values()]
        side_dir = Path(__file__).resolve().parent / C.PHOTO_CACHE_DIR
        mv = self._sidecar_version()
        for p in gone:
            try:
                rp = Path(p).resolve()
                if not any(r in rp.parents for r in roots):
                    continue
                try:
                    stt = rp.stat()
                    names = [f"{rp.name}.{stt.st_size}.{int(stt.st_mtime)}.{mv}.pkl"] if mv else []
                except OSError:
                    names = []
                rp.unlink()
                self.discarded += 1
                # the photo analyser keeps a feature cache `<photo name>.<size>.<mtime>.<ver>.pkl` (~45 KB each): drop it too
                for d in {side_dir, *roots}:
                    for nm in names:
                        try:
                            os.remove(d / nm)
                        except OSError:
                            pass
            except OSError:
                pass

    def _sidecar_version(self):
        if self._mv is None:
            try:
                import photo_local
                self._mv = photo_local._models_version()
            except Exception:
                self._mv = ""
        return self._mv

    # ------------------------------------------------------------------ workers
    def _roles(self):
        n = self.n_agents
        if "photo" not in self.kinds:
            return ["form"] * n
        if "form" not in self.kinds:
            return ["photo"] * n
        if self.readers or self.analysts:
            nf, npho = max(1, int(self.readers or 0)), max(1, int(self.analysts or 0))
            return ["form"] * nf + ["photo"] * npho
        # photo analysts are mostly idle (one photo batch per row is quick): 2 readers per analyst (--agents 18 -> 12 + 6)
        nf = max(1, round(n * 2 / 3)) if n > 1 else 1
        return ["form"] * nf + ["photo"] * (n - nf)

    def _make_workers(self):
        counts = collections.Counter()
        for role in self._roles():
            counts[role] += 1
            label = ("Form reader" if role == "form" else "Photo analyst") + f" #{counts[role]}"
            w = _Worker(f"{role}{counts[role]}", role, label)
            self.workers.append(w)
            if self.prog:
                self.prog.add_agent(w.name, label)
            self._spawn(w)
        if self.prog:
            for k in range(1, self.n_dl + 1):
                self.prog.add_agent(f"dl{k}", f"Downloader #{k}")

    def _spawn(self, w):
        parent, child = self.mpctx.Pipe(duplex=True)
        if self.inline:
            w.proc = threading.Thread(target=_worker_main, args=(w.name, w.role, child, self.engine_spec), daemon=True)
        else:
            w.proc = self.mpctx.Process(target=_worker_main, args=(w.name, w.role, child, self.engine_spec), daemon=True)
        w.proc.start()
        if not self.inline:
            child.close()
        w.conn, w.state, w.task = parent, "starting", None
        if self.prog:
            self.prog.agent(w.name, state="starting", docket="", task="loading models")

    def _kill(self, w):
        try:
            if not self.inline and w.proc.is_alive():
                w.proc.terminate()
                w.proc.join(2)
        except Exception:
            pass
        try:
            w.conn.close()
        except Exception:
            pass

    def _shutdown(self, feeder):
        if self._loop and self._feed_task:
            try:
                self._loop.call_soon_threadsafe(self._feed_task.cancel)
            except RuntimeError:
                pass
        for w in self.workers:
            try:
                w.conn.send(None)
            except Exception:
                pass
        t_end = time.time() + 2.0
        for w in self.workers:
            try:
                w.proc.join(max(0.0, t_end - time.time()))
            except Exception:
                pass
        for w in self.workers:
            self._kill(w)
        feeder.join(timeout=3)

    # ------------------------------------------------------------------ coordinator
    def _coordinate(self):
        while not self.stop_evt.is_set():
            if self.pause_file and os.path.exists(self.pause_file):
                if self.prog:
                    self.prog.set_status("Paused")
                time.sleep(0.5)
                continue
            if self.prog and self.prog.status == "Paused":
                self.prog.set_status("Running")
            with self.lock:
                finished = self.feeder_done and (self.finalized >= len(self.todo) or (
                    not self.state and not any(self.pending.values()) and not any(w.state == "busy" for w in self.workers)))
            if finished:
                return
            self._dispatch()
            conns = [w.conn for w in self.workers if w.state in ("starting", "idle", "busy")]
            try:
                ready = mpc.wait(conns, timeout=0.2) if conns else []
                if not conns:
                    time.sleep(0.2)
            except (OSError, ValueError):
                ready = []
            by_conn = {w.conn: w for w in self.workers}
            for c in ready:
                w = by_conn.get(c)
                if w is None:
                    continue
                try:
                    msg = c.recv()
                except (EOFError, OSError):
                    self._on_death(w, "worker exited")
                    continue
                self._on_msg(w, msg)
            self._health()
            self._revive_dead()
            self._flush_if_no_workers()
            self._autoscale()
            self._pipeline()

    # ------------------------------------------------------------------ autoscaler (fixed team, moving roles)
    # The team size stays what the user declared (downloaders + readers + analysts). Roles move with the work:
    #  * downloaders pause while plenty of downloaded work is waiting, and each paused downloader's slot becomes one more
    #    reader/analyst agent (for whichever queue is longer) - capped at logical CPUs - 2 and by free RAM;
    #    when the downloaders resume, those extra agents are removed again once idle;
    #  * readers and analysts switch role when one queue is full and the other empty (both engines are loaded in every
    #    agent, so a switched agent works at once). At least one of each role is kept.
    AUTO_RAM_MB = 4000         # never add an agent when less than this much RAM is free (an agent needs ~350-700 MB)
    AUTO_LOW_RAM_MB = 2500     # below this the idle extra agents are removed again
    AUTO_ABS_MAX = 24          # more agents than this never help (the downloads are the limit) and only use RAM
    AUTO_DEATH_PAUSE = 180.0   # seconds without adding agents after one has crashed
    AUTO_IDLE_SEC = 15.0       # an added agent must be idle this long before it is removed (no flapping)

    def _live(self):
        return [w for w in self.workers if w.state in ("starting", "idle", "busy")]

    def _autoscale(self):
        """Runs every 0.5 s. Splits the agents between reading and analysing in proportion to the waiting WORK
        (queue length x average job time) and acts at once: idle agents switch immediately, busy ones from their next job;
        paused downloaders' slots are filled with new agents all together (RAM permitting)."""
        if not self.autoscale:
            return
        now = time.time()
        if now - self._last_scale < 0.5:
            return
        self._last_scale = now
        with self.lock:
            wf, wp = len(self.pending["form"]), len(self.pending["photo"])
        live = self._live()
        both = {"form", "photo"} <= self.kinds
        work = {"form": wf * self._avg["form"], "photo": wp * self._avg["photo"]}
        if now - self._cpu_t >= 1.5:          # measure the machine CPU load
            self._cpu_t = now
            ct = _cpu_times()
            if ct and self._cpu_prev:
                di, dt = ct[0] - self._cpu_prev[0], ct[1] - self._cpu_prev[1]
                if dt > 0:
                    self.cpu = max(0.0, min(100.0, 100.0 * (1 - di / dt)))
                    if self.prog and hasattr(self.prog, "set_cpu"):
                        self.prog.set_cpu(self.cpu)
            self._cpu_prev = ct
        want = self.n_agents + len(self._dl_paused)               # the declared team, slots moved from paused downloaders
        target = min(self.max_workers, want)
        # beyond logical CPUs - 2 only while the CPU really has room (< 80 %), one agent per 3 s so the load can be re-measured
        calm = now - self._last_death >= self.AUTO_DEATH_PAUSE
        cpu_room = (self.hard_cap is None and self.cpu is not None and self.cpu < 80 and now - self._grow_t >= 3.0
                    and len(live) < self.AUTO_ABS_MAX and calm)
        if cpu_room and want > target:
            target = min(want, len(live) + 1)

        # 1) grow: fill the paused downloaders' slots now (each agent ~350 MB; keep AUTO_RAM_MB free)
        n_add = 0
        if len(live) < target and wf + wp > 0 and calm:
            spare = (_free_ram_mb() - self.AUTO_RAM_MB) // 600
            n_add = int(max(0, min(target - len(live), spare)))
            if n_add and len(live) + n_add > self.max_workers:
                self._grow_t = now
        total = len(live) + n_add

        # 2) the split the waiting work asks for (at least one of each role)
        cur_f = sum(1 for w in live if w.role == "form")
        if both and wf + wp > 0 and total >= 2:
            share = work["form"] / max(work["form"] + work["photo"], 1e-9)
            want_f = min(total - 1, max(1, round(total * share)))
        else:
            want_f = cur_f + (n_add if "form" in self.kinds and not both else 0) if not both else cur_f
        for _ in range(n_add):
            role = ("form" if cur_f < want_f else "photo") if both else next(iter(self.kinds & {"form", "photo"}), "form")
            self._add_worker(role)
            cur_f += role == "form"
        if n_add:
            live = self._live()

        # 3) switch existing agents towards that split, all at once, when the imbalance is real
        #    (busiest role has > 1.5x the waiting work per agent of the other and at least 8 s more)
        if both and want_f != cur_f:
            nf = max(cur_f, 1)
            npo = max(len(live) - cur_f, 1)
            per_f, per_p = work["form"] / nf, work["photo"] / npo
            hi, lo = max(per_f, per_p), min(per_f, per_p)
            if hi > 1.5 * lo and hi - lo >= 8:
                to, frm = ("form", "photo") if want_f > cur_f else ("photo", "form")
                donors = [w for w in live if w.role == frm and w.state != "starting"]
                # idle first, then agents already helping the busy role, then busy ones (they switch after this job)
                donors.sort(key=lambda d: (d.state != "idle", not (d.task and d.task["kind"] == to)))
                for w in donors[:abs(want_f - cur_f)]:
                    self._set_role(w, to)

        # 4) shrink: downloaders are back (or the CPU is overloaded), so give extra slots back (only agents idle for a while)
        overloaded = self.cpu is not None and self.cpu > 92 and len(live) > self.max_workers
        low_ram = _free_ram_mb() < self.AUTO_LOW_RAM_MB and len(live) > self.n_agents
        if len(live) > target or overloaded or low_ram:
            for w in live:
                if w.extra and w.state == "idle" and now - w.t_idle > self.AUTO_IDLE_SEC:
                    self._retire(w)
                    break

    def _next_label(self, role):
        nums = [int((re.search(r"#(\d+)", w.label) or [0, 0])[1]) for w in self.workers
                if w.role == role and w.state not in ("retired",)]
        n = 1
        while n in nums:
            n += 1
        return ("Form reader" if role == "form" else "Photo analyst") + f" #{n}"

    def _add_worker(self, role):
        self._wid = getattr(self, "_wid", 0) + 1
        w = _Worker(f"auto{self._wid}", role, self._next_label(role))
        w.extra = True
        self.workers.append(w)
        if self.prog:
            self.prog.add_agent(w.name, w.label)
            self.prog.agent(w.name, auto=True)
        self._spawn(w)

    def _set_role(self, w, role):
        w.role, w.label = role, self._next_label(role)
        if self.prog:
            self.prog.agent(w.name, role=w.label, moved=True)

    def _retire(self, w):
        try:
            w.conn.send(None)
        except Exception:
            pass
        w.state = "retired"
        if self.prog and hasattr(self.prog, "remove_agent"):
            self.prog.remove_agent(w.name)

    def _dl_allowed(self):
        """how many downloaders may start a new docket now: all of them normally; only 2 while plenty of downloaded work
        is already waiting for readers/analysts (more downloads would only pile up)."""
        if not self.autoscale:
            return self.n_dl
        with self.lock:
            waiting = len(self.pending["form"]) + len(self.pending["photo"])
        live = len(self._live()) or 1
        if waiting >= 2 * live:
            return min(self.n_dl, 2)
        if waiting >= live:
            return max(2, self.n_dl // 2)
        return self.n_dl

    def _dispatch(self):
        # every agent first takes work of its own role (readers read forms, photo analysts check photos). An agent whose own
        # queue is empty then HELPS the other role: every agent process has both engines loaded, so an idle analyst reads a
        # waiting form (and an idle reader checks waiting photos). This keeps all CPU cores busy without starting more
        # processes - e.g. 3 readers + 2 analysts become 5 readers while forms pile up and no photos are waiting.
        self._dispatch_pass(False)
        self._dispatch_pass(True)

    def _dispatch_pass(self, helping_pass):
        for w in self.workers:
            if w.state != "idle":
                continue
            with self.lock:
                task = None
                kinds = ("photo" if w.role == "form" else "form",) if helping_pass else (w.role,)
                for kind in kinds:
                    if self.pending[kind]:
                        task = self.pending[kind].popleft()
                        break
            if task is None:
                continue
            try:
                w.conn.send(task)
            except (OSError, ValueError):
                with self.lock:
                    self.pending[task["kind"]].appendleft(task)
                self._on_death(w, "pipe closed")
                continue
            w.state, w.task, w.t_dispatch = "busy", task, time.time()
            self._tl(task["i"], "s_" + task["kind"])
            if self.prog:
                helping = "" if task["kind"] == w.role else " (helping)"
                self.prog.agent(w.name, state="busy", docket=str(task["docket"]), task=task["kind"] + helping)

    def _on_msg(self, w, msg):
        kind = msg[0]
        if kind == "ready":
            w.state = "idle"
            w.t_idle = time.time()
            self.engine_label = msg[2] if len(msg) > 2 else self.engine_label
            if self.prog:
                self.prog.agent(w.name, state="idle", task="")
        elif kind == "fatal":
            w.respawns += 99  # the engines cannot be loaded; do not respawn-loop
            self._on_death(w, "engine load failed: " + str(msg[1]))
        elif kind == "done":
            _, tid, res, secs = msg
            task, w.task, w.state = w.task, None, "idle"
            w.t_idle = time.time()
            w.respawns = 0              # it has worked again: its restart budget is full again
            if task is not None:
                self._tl(task["i"], "e_" + task["kind"])
            if self.prog:
                ok = res.get("_state") != "error"
                self.prog.agent(w.name, state="idle" if ok else "error", docket="", task="", finished_secs=secs)
            if task is not None and task["id"] == tid:
                self._part_done(task, res, secs)

    @staticmethod
    def _exit_info(w):
        """why did the agent process end: exit code (Windows codes shown in hex), free RAM and CPU load right now"""
        try:
            code = getattr(w.proc, "exitcode", None)
        except Exception:
            code = None
        txt = "exit code ?"
        if code is not None:
            if code < 0:
                txt = f"exit code {code} (killed by signal {-code})"
            else:
                hexc = f" = 0x{code & 0xFFFFFFFF:08X}" if code > 255 else ""
                txt = f"exit code {code}{hexc}"
                if code & 0xFFFFFFFF == 0xC0000005:
                    txt += " (access violation)"
                elif code & 0xFFFFFFFF in (0xC0000409, 0xC0000374):
                    txt += " (crash in a native library)"
                elif code == 137:
                    txt += " (killed - out of memory?)"
        return txt + f", free RAM {_free_ram_mb() / 1024:.1f} GB"

    RESPAWN_DELAYS = (3, 15, 60, 180, 300)      # seconds to wait before the 1st, 2nd, ... restart of a crashed agent
    RESPAWN_TRIES = 20                           # then it is left dead (a 'fatal' engine-load error is never retried)

    def _on_death(self, w, why):
        task, w.task = w.task, None
        if w.state == "starting":
            why += " while starting up (the models did not load; the Python error is in the terminal window)"
        w.state = "dead"
        self._kill(w)
        info = self._exit_info(w)
        self.errors += 1
        self._last_death = time.time()          # the balancer stops adding agents for a while after a crash
        if self.prog:
            self.prog.agent(w.name, state="error", docket="", task="crashed - restarting soon" if w.respawns < self.RESPAWN_TRIES else why[:60])
            self.prog.error(f"{w.label}: {why} [{info}; cpu {('%.0f' % self.cpu) if self.cpu is not None else '?'}%]" + (f" while on {task['docket']}" if task else ""))
        if task is not None:
            if task["attempt"] == 0:
                task["attempt"] = 1
                with self.lock:
                    self.pending[task["kind"]].appendleft(task)
            else:
                self._part_done(task, {"_state": "error", "_error": f"worker failed twice: {why}"[:200]}, 0.0)
        if w.respawns < self.RESPAWN_TRIES:
            # wait before the restart (3 s, 15 s, 1 min, 3 min, 5 min...) instead of restarting at once: a crash loop at start-up
            # (full disk, no memory for a moment) used to burn all attempts within seconds and the agent never came back
            delay = self.RESPAWN_DELAYS[min(w.respawns, len(self.RESPAWN_DELAYS) - 1)]
            w.respawns += 1
            w.revive_at = time.time() + delay

    def _revive_dead(self):
        now = time.time()
        for w in self.workers:
            if w.state == "dead" and w.revive_at and now >= w.revive_at and not self.stop_evt.is_set():
                w.revive_at = 0.0
                self._spawn(w)

    def _health(self):
        now = time.time()
        for w in self.workers:
            if w.state in ("starting", "idle", "busy") and not self.inline and not w.proc.is_alive():
                # drain anything it managed to send before dying
                try:
                    while w.conn.poll():
                        self._on_msg(w, w.conn.recv())
                except (EOFError, OSError):
                    pass
                if w.state != "dead":
                    self._on_death(w, "worker process died")
            elif w.state == "busy" and now - w.t_dispatch > self.task_timeout:
                self._on_death(w, f"task timed out after {self.task_timeout:.0f}s")

    def _flush_if_no_workers(self):
        if any(w.state != "dead" or w.revive_at for w in self.workers):      # a crashed agent that is waiting to restart counts
            return
        with self.lock:
            tasks = [t for k in self.pending for t in self.pending[k]]
            for k in self.pending:
                self.pending[k].clear()
        for t in tasks:
            self._part_done(t, {"_state": "error", "_error": "no working agents left"}, 0.0)
        if self.feeder_done and not tasks:
            pass

    # ------------------------------------------------------------------ row state
    def _add_task(self, i, kind, paths, extra=None):
        with self.lock:
            self._task_id += 1
            task = {"id": self._task_id, "i": i, "kind": kind, "docket": self.rows[i].get("docket_id"), "paths": [str(p) for p in paths],
                    "row": {k: self.rows[i].get(k) for k in ROW_FIELDS}, "attempt": 0}
            if extra:
                task.update(extra)
            self.pending[kind].append(task)
        self._tl(i, "q_" + kind)

    def _part_done(self, task, res, secs):
        if task.get("attempt", 0) > 0:          # this job crashed / timed out before and was tried again
            with self.lock:
                if task["i"] in self.state:
                    self.state[task["i"]]["retried"] = True
        if secs and secs > 0:
            k = task.get("kind")
            if k in self._avg:
                self._avg[k] = 0.8 * self._avg[k] + 0.2 * float(secs)
        with self.lock:
            st = self.state[task["i"]]
            st["parts"][task["kind"]] = res
            st["secs"] += secs
            st["need"] -= 1
            complete = st["need"] <= 0 and st["prepared"]
        if complete:
            self._finalize(task["i"])

    def _prepared(self, i):
        with self.lock:
            st = self.state[i]
            st["prepared"] = True
            complete = st["need"] <= 0
        if complete:
            self._finalize(i)

    @staticmethod
    def _live_cells(row, form, photos, ev):
        def yn(v):
            return "" if v is None else ("Yes" if v else "No")
        f = form if isinstance(form, dict) and form.get("_state") not in ("error", "not_found", "no_link", "skipped") else {}
        p = photos if isinstance(photos, dict) else {}
        fa, fl = ev.get("form_area"), ev.get("form_loss")
        if f:                                    # same words as the Excel instead of an empty cell
            if fa is None:
                fa = "Can't read" if f.get("area_written", True) else "Blank"
            if fl is None:
                fl = "Can't read" if f.get("loss_written", True) else "Blank"
        elif form is not None:
            fa = fl = "No form"
        ok3 = bool(f) and f.get("is_proforma3") is not False    # signatures/remarks are Proforma-3 geometry: meaningless otherwise
        sd = str(p.get("stamp_date") or p.get("photo_date") or "")
        photo_date = f"{sd[:2]}-{sd[2:4]}-{sd[4:8]}" if len(sd) == 8 and sd.isdigit() else sd
        if not ok3:
            remarks_cell = "N/A" if f else ""
        else:
            remarks_cell = f.get("remarks_text") or yn(f.get("remarks_written"))
        return {"docket": row.get("docket_id"), "farmer": row.get("farmer_name"), "village": row.get("village"), "surveyor": row.get("surveyor_name"),
                "verdict": ev.get("verdict"), "confidence": ev.get("confidence"),
                "form_no": f.get("form_no") if (f.get("form_no_conf") if f.get("form_no_conf") is not None else 1) >= 0.9 else "",
                "po_id": f.get("po_id") or "",
                "area_form": fa, "loss_form": fl, "area_app": row.get("affected_area_pct"), "loss_app": row.get("crop_loss_pct"),
                "match": ev.get("match"),
                "farmer_sig": yn(f.get("farmer_signed")) if ok3 else ("N/A" if f else ""),
                "company_sig": yn(f.get("company_signed")) if ok3 else ("N/A" if f else ""),
                "worker_sig": yn(f.get("worker_signed")) if ok3 else ("N/A" if f else ""),
                "govt_sig": yn(None if f.get("worker_signed") is None and f.get("officer_signed") is None else bool(f.get("worker_signed") or f.get("officer_signed"))) if ok3 else ("N/A" if f else ""),
                "photo_date": photo_date, "survey_remarks": remarks_cell,
                "photo_is_form": "Yes" if p.get("scene_type") == "paper form" else "",
                "person": "", "flags": "; ".join(ev.get("flags") or []), "remark": ev.get("remark")}

    def _finalize(self, i):
        with self.lock:
            st = self.state[i]
            if st.get("final"):
                return
            st["final"] = True
        self._tl(i, "final")
        row = self.rows[i]
        form = st["parts"].get("form") if "form" in self.kinds else {"_state": "skipped"}
        photos = st["parts"].get("photo") if "photo" in self.kinds else {"_state": "skipped"}
        if isinstance(photos, dict) and photos.get("_state") != "skipped":
            photos["_n_photos"] = st.get("n_photos", 0)
        gps = self.ctx["gps"][i] if self.ctx.get("gps") else {}
        dfl = self.ctx["dflags"][i] if self.ctx.get("dflags") else ""
        risk = self.ctx["risk"][i] if self.ctx.get("risk") else {}
        try:
            ev = remarks.evaluate(row, form, photos, gps, dfl, risk)
        except Exception as e:  # remark building must never lose the row
            ev = {"remark": f"Remark could not be built ({type(e).__name__}: {e})", "verdict": "Manual QC Required", "confidence": "Low",
                  "flags": ["Internal error"], "counters": [], "match": "NA", "form_area": None, "form_loss": None}
            if self.prog:
                self.prog.error(f"remark build failed for {row.get('docket_id')}: {e}")
        res = {"engine": "local", "form": form, "photo": photos,
               "pdf_status": _status(form), "photo_status": _status(photos),
               "verdict": ev["verdict"], "confidence": ev["confidence"], "flags": ev["flags"], "remark": ev["remark"], "remark_detail": ev.get("remark_detail", ""),
               "match": ev["match"], "form_area": ev["form_area"], "form_loss": ev["form_loss"],
               "n_photos": st.get("n_photos", 0), "secs": round(st["secs"], 2),
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        redone = bool(st.get("retried"))
        try:                                    # tools/failed_dockets.py --retry leaves a note for the dockets it sent back
            mg = getattr(self.ck["results"], "meta_get", None)
            redone = redone or bool(mg and mg("redo:" + str(self.keys[i])) == "1")
        except Exception:
            pass
        if redone:
            res["redone"] = True
        with self.lock:
            self.ck["results"][self.keys[i]] = res
            self.finalized += 1
            self.state.pop(i, None)
        if self.discard_media:
            self._release(st)
        if self.prog:
            failed = verdict_label(res) == "Failed"
            self.prog.row_done(row.get("docket_id"), ev["verdict"], ev["remark"], list(ev["counters"]) + (["failed"] if failed else []))
            try:
                cells = self._live_cells(row, form, photos, ev)
                cells["verdict"] = verdict_label(res)
                self.prog.add_row(cells)
            except Exception as e:  # the live table is cosmetic; never lose a row over it - but say so on the dashboard
                self.prog.error(f"live table: row {row.get('docket_id')} not shown ({type(e).__name__}: {e})")
        if self.on_row:
            try:
                self.on_row(i, res)
            except Exception:
                pass
        if self._loop and self._sem:
            try:
                self._loop.call_soon_threadsafe(self._sem.release)
            except RuntimeError:
                pass

    # ------------------------------------------------------------------ downloader side (asyncio thread)
    def _feeder_main(self):
        try:
            asyncio.run(self._feed())
        except BaseException as e:  # noqa
            if self.prog and not isinstance(e, asyncio.CancelledError):
                self.prog.error(f"downloader crashed: {type(e).__name__}: {e}")
        finally:
            self.feeder_done = True

    async def _gate(self):
        """Global polite rate limit on real network requests."""
        if self.rate <= 0:
            return
        now = time.monotonic()
        slot = max(now, self._next_slot)
        self._next_slot = slot + 1.0 / self.rate
        if slot > now:
            await asyncio.sleep(slot - now)

    async def _feed(self):
        import httpx
        self._loop = asyncio.get_running_loop()
        self._feed_task = asyncio.current_task()
        self._sem = asyncio.Semaphore(self.max_inflight)
        q: asyncio.Queue = asyncio.Queue(maxsize=self.n_dl * 2)
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=self.n_dl * 2),
                                     headers={"User-Agent": "Mozilla/5.0 (compatible; CLAP-QC-offline)"}) as http:
            async def producer():
                for i in self.todo:
                    if self.stop_evt.is_set():
                        break
                    await self._sem.acquire()
                    await q.put(i)
                for _ in range(self.n_dl):
                    await q.put(None)

            async def consumer(k):
                name = f"dl{k}"
                while True:
                    while not self.stop_evt.is_set() and k > self._dl_allowed():
                        if k not in self._dl_paused:
                            self._dl_paused.add(k)
                            if self.prog:
                                self.prog.agent(name, state="idle", docket="", task="paused")
                        await asyncio.sleep(0.5)
                    if k in self._dl_paused:
                        self._dl_paused.discard(k)
                        if self.prog:
                            self.prog.agent(name, state="idle", docket="", task="")
                    i = await q.get()
                    if i is None or self.stop_evt.is_set():
                        if self.prog:
                            self.prog.agent(name, state="idle", docket="", task="")
                        return
                    t = time.time()
                    if self.prog:
                        self.prog.agent(name, state="busy", docket=str(self.rows[i].get("docket_id")), task="fetching media")
                    try:
                        await self._prepare(i, http)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        self._prepare_failed(i, e)
                    if self.prog:
                        self.prog.agent(name, state="idle", docket="", task="", finished_secs=time.time() - t)

            await asyncio.gather(producer(), *(consumer(k) for k in range(1, self.n_dl + 1)))

    def _prepare_failed(self, i, e):
        with self.lock:
            st = self.state.setdefault(i, {"need": 0, "parts": {}, "secs": 0.0, "prepared": False})
        for kind in self.kinds:
            with self.lock:
                if kind not in st["parts"] and st["need"] <= 0:
                    st["parts"][kind] = {"_state": "error", "_error": f"{type(e).__name__}: {e}"[:160]}
        self._prepared(i)

    async def _get(self, http, url, kind, st=None):
        cache = self.cache[kind]
        p = Path(cache) / hashlib.sha1(url.encode()).hexdigest()
        cached = p.exists() and p.stat().st_size
        if not cached:
            await self._gate()
        timeout = C.PDF_TIMEOUT_SEC if kind == "form" else C.PHOTO_TIMEOUT_SEC
        raw = await fetch(http, url, cache, timeout)
        if not cached:
            try:
                nb = Path(raw).stat().st_size
                if st is not None:
                    st["bytes"] = st.get("bytes", 0) + nb
                if self.prog and hasattr(self.prog, "net_add"):
                    self.prog.net_add(nb)
            except OSError:
                pass
        got = _with_ext(raw)
        if st is not None:
            self._track(st, raw, got)
        return got

    async def _prepare(self, i, http):
        from photo_qc import split_urls
        row = self.rows[i]
        docket = str(row.get("docket_id")).strip()
        with self.lock:
            self.state[i] = st = {"need": 0, "parts": {}, "secs": 0.0, "prepared": False, "n_photos": 0}
        self._tl(i, "dl_start")
        forms, photos = classify_local(self.local_map.get(docket, {}), docket, row.get("pdf_url"))
        tasks = []
        if "form" in self.kinds:
            url = str(row.get("pdf_url") or "").replace("_x000D_", "").strip()
            has_url = url.startswith("http")
            fpath, err = (forms[0] if forms else None), None
            if fpath is None and has_url:
                try:
                    fpath = await self._get(http, url, "form", st)
                except Unavailable as e:
                    err = str(e)
                except Exception as e:
                    err = f"{type(e).__name__}"
            if fpath is not None:
                tasks.append(("form", [fpath], None))
                st["form_path"] = str(fpath)
            elif has_url:
                st["parts"]["form"] = {"_state": "not_found", "_error": err or "unavailable"}
            else:
                st["parts"]["form"] = {"_state": "no_link"}
        if "photo" in self.kinds:
            paths = list(photos)[:C.MAX_PHOTOS_PER_ROW]
            urls = split_urls(row.get("media_urls"))
            err = None
            for u in urls[:max(0, C.MAX_PHOTOS_PER_ROW - len(paths))] if not paths else []:
                try:
                    got = await self._get(http, u, "photo", st)
                    with open(got, "rb") as fh:
                        head = fh.read(16)
                    if image_media_type(head):
                        paths.append(got)
                    else:       # the portal answers HTTP 200 with {"error":"Media not found."} for deleted photos
                        err = "photo not found on portal"
                except Unavailable as e:
                    err = str(e)
                except Exception as e:
                    err = type(e).__name__
            if paths:
                st["n_photos"] = len(paths)
                tasks.append(("photo", paths, {"form_path": st.get("form_path")}))
            elif urls:
                st["parts"]["photo"] = {"_state": "not_found", "_error": err or "unavailable"}
            else:
                st["parts"]["photo"] = {"_state": "no_link"}
        with self.lock:
            st["need"] = len(tasks)
        self._tl(i, "dl_end")
        self._tl(i, "mb", round(st.get("bytes", 0) / 1e6, 2))
        self._tl(i, "files", sum(len(p) for _, p, _ in tasks))
        for kind, paths, extra in tasks:
            self._add_task(i, kind, paths, extra)
        self._prepared(i)


def _status(part):
    s = (part or {}).get("_state")
    return "OK" if s == "ok" else ("Error" if s == "error" else ("Unavailable" if s in ("not_found", "no_link") else ("Skipped" if s == "skipped" else None)))


# ============================================================================ legacy async adapters (old code paths)
async def process_pdf(row, client, http, tracker):
    import local_ocr
    local = row.get("_local_pdfs") or []
    url = str(row.get("pdf_url") or "").replace("_x000D_", "").strip()
    if not local and not url.startswith("http"):
        return {"pdf_status": "Unavailable", "pdf_error": "no url"}
    try:
        path = local[0] if local else await fetch(http, url, C.PDF_CACHE_DIR, C.PDF_TIMEOUT_SEC)
        return await asyncio.to_thread(local_ocr.extract, path, num(row.get("affected_area_pct")), num(row.get("crop_loss_pct")))
    except Unavailable as e:
        return {"pdf_status": "Unavailable", "pdf_error": str(e)}
    except Exception as e:
        return {"pdf_status": "Error", "pdf_error": f"{type(e).__name__}: {e}"[:200]}


async def process_photo(row, client, http, tracker):
    import photo_local
    from photo_qc import split_urls
    paths = list(row.get("_local_photos") or [])[:C.MAX_PHOTOS_PER_ROW]
    for u in split_urls(row.get("media_urls"))[:max(0, C.MAX_PHOTOS_PER_ROW - len(paths))]:
        try:
            paths.append(await fetch(http, u, C.PHOTO_CACHE_DIR, C.PHOTO_TIMEOUT_SEC))
        except Unavailable:
            pass
    if not paths:
        return {"photo_status": "Unavailable", "photo_error": "no photos"}
    try:
        return await asyncio.to_thread(photo_local.analyse, paths, row)
    except Exception as e:
        return {"photo_status": "Error", "photo_error": f"{type(e).__name__}: {e}"[:200]}
