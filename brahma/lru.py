# SPDX-License-Identifier: AGPL-3.0-only
"""LRU expert cache: synaptic pruning (Section 13).

Bounded in-RAM expert pool backed by the shard's NVMe directory. Experts with
in-flight requests are pinned and skipped during eviction; dirty experts are
written back before they are dropped.

Files (weights.py): `<eid>.safetensors` is the expert (FP16, the source of truth, often a hard
link to the model's file); `<eid>.<precision>.kernel` (fp32, int8 or a ggml format) is the built
kernel at that precision, kept so the next miss is one read. A kernel file this node built is used
only while the expert file it was built from is unchanged (same inode, size and mtime) and, when
weights are checked (`check`), only after this process checked that expert file.

A model can also ship kernel files (`brahma quantize`: `experts/<eid>.<format>.kernel` next to the
expert files), so no node quantizes a 4-bit expert on its miss path. Those name the expert file
they were built from by its release digest and size (`src_digest`, `src_size`) instead of a local
inode; with weights checked, one is used only when `check_kernel` accepts it (a signed release that
lists it), and otherwise the node builds from the expert file as usual. Torch.save copies from before (`*.pt`) are never read and
left alone: an older install may share this data directory.
"""
from __future__ import annotations

import glob
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Callable


from . import weights as W
from .multimodel import EXPERT_ID as MM_EXPERT_ID, split_eid
from .weights import write_atomic  # noqa: F401  (re-exported: node.py and tests import it from here)

log = logging.getLogger("brahma.lru")

# An expert id names a file under the NVMe directory, and peers send ids: only "L<layer>.E<index>",
# optionally after "<model slug>:" (an extra model's expert, multimodel.py), whose files live in the
# subdirectory <model slug>/.
EXPERT_ID = MM_EXPERT_ID


def check_expert_id(expert_id) -> str:
    """The id itself if it is a well-formed expert id; ValueError otherwise (never a path)."""
    if not isinstance(expert_id, str) or not EXPERT_ID.fullmatch(expert_id):
        raise ValueError(f"bad expert id {str(expert_id)[:40]!r}")
    return expert_id


class LRUExpertCache:
    def __init__(self, nvme_dir: str, max_experts: int,
                 on_evict: Callable[[str], None] | None = None,
                 loader: Callable[[str], dict] | None = None, keep_fp16: bool = False,
                 prepare: Callable[[dict], object] | None = None):
        self.nvme_dir = nvme_dir
        os.makedirs(nvme_dir, exist_ok=True)
        self.max_experts = max(1, max_experts)
        # weigh(eid) -> an expert's RAM in units of the primary model's expert (multimodel.py: one
        # cache for several models); None: every expert weighs 1 and max_experts is a count.
        self.weigh: Callable[[str], float] | None = None
        self._units = 0.0
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.dirty: set[str] = set()
        self.pinned: dict[str, int] = {}
        self.on_evict = on_evict
        self.loader = loader            # reads the model source's weights when this node has no file
        self.keep_fp16 = keep_fp16      # real models: half the RAM, upcast per call
        self.prepare = prepare          # raw {gate, up, down} -> compute-ready kernel, once per load
        # swiglu_limit(eid) -> the SwiGLU clamp of the expert's model (arch.swiglu_limit, DeepSeek-V4),
        # set on every kernel that enters the cache; None: no clamp
        self.swiglu_limit: Callable[[str], float] | None = None
        # integrity: check(eid, raw file bytes or weights) raises to refuse them
        self.check: Callable[[str, object], None] | None = None
        self.kernel_dtype: str | None = None    # "fp32" | "int8": keep kernel files at this precision
        self.kernel_files = True
        # source_kernel(eid, precision) -> the model's shipped kernel file for it, or None
        self.source_kernel: Callable[[str, str], str | None] | None = None
        # check_kernel(eid, raw kernel file bytes, its metadata) raises to refuse a shipped kernel file
        self.check_kernel: Callable[[str, object, dict], None] | None = None
        self._checked: dict[str, tuple] = {}    # eid -> identity of the expert file check() passed
        self._lock = threading.RLock()
        self.hits = self.misses = self.evictions = 0
        self.kernel_reads = self.kernel_writes = 0
        self._writer = None                     # one background thread writes kernel files
        self._pending: set[str] = set()
        self._built: set[str] = set()           # experts built from their expert file once already
        self._demand = 0                        # misses reading from disk now (get)
        self._warming: set[str] = set()         # guesses reading from disk now (warm)
        self.warms = self.warm_drops = 0
        for kp in self._kernel_files():                                      # orphans of dropped experts
            eid = os.path.basename(kp)[:-len(W.KERNEL_EXT)].rsplit(".", 1)[0]      # L0.E1.fp32.kernel
            if not os.path.exists(W.expert_path(os.path.dirname(kp), eid)):
                try:
                    os.remove(kp)
                except OSError:
                    pass

    def _kernel_files(self) -> list[str]:
        """Kernel files of every model's experts (the primary's at the top, extra models' in their
        subdirectories)."""
        return glob.glob(os.path.join(self.nvme_dir, f"*{W.KERNEL_EXT}")) + \
            glob.glob(os.path.join(self.nvme_dir, "*", f"*{W.KERNEL_EXT}"))

    def dir_of(self, expert_id: str) -> str:
        """The directory an expert's files live in: the NVMe directory, or for an extra model's
        expert its subdirectory (made on first use)."""
        ns, _ = split_eid(check_expert_id(expert_id))
        if not ns:
            return self.nvme_dir
        d = os.path.join(self.nvme_dir, ns)
        os.makedirs(d, exist_ok=True)
        return d

    def path(self, expert_id: str) -> str:
        d = self.dir_of(expert_id)
        p = W.expert_path(d, split_eid(expert_id)[1])
        if os.path.dirname(os.path.abspath(p)) != os.path.abspath(d) or \
                os.path.commonpath([os.path.abspath(d), os.path.abspath(self.nvme_dir)]) != os.path.abspath(self.nvme_dir):
            raise ValueError(f"expert path escapes {self.nvme_dir}")
        return p

    def kernel_path(self, expert_id: str, dtype: str) -> str:
        if dtype not in _kernel_names():
            raise ValueError(f"no kernel files for {dtype}")
        return os.path.join(self.dir_of(expert_id), f"{split_eid(expert_id)[1]}.{dtype}{W.KERNEL_EXT}")

    def _weight(self, expert_id: str) -> float:
        w = self.weigh
        return 1.0 if w is None else float(w(expert_id))

    def set_weigh(self, weigh: Callable[[str], float] | None) -> None:
        """Weigh experts by RAM (see __init__); recounts what is cached and evicts past the budget."""
        with self._lock:
            self.weigh = weigh
            self._units = sum(self._weight(e) for e in self.cache)
            self._evict_if_needed()

    def units(self) -> float:
        """RAM the cached experts take, in primary-model experts (their count with one model)."""
        with self._lock:
            return self._units if self.weigh is not None else float(len(self.cache))

    def tag(self, expert_id: str):
        """Identity of the expert file (inode, size, mtime), None when there is none."""
        try:
            st = os.stat(self.path(expert_id))
            return (st.st_ino, st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def mark_checked(self, expert_id: str):
        """Record that the expert file as it is now passed the caller's checks; returns its identity."""
        tag = self.tag(expert_id)
        if tag is not None:
            self._checked[expert_id] = tag
        return tag

    def set_kernel_dtype(self, dtype: str | None) -> None:
        """The precision kernels are built at now (a kernels.KERNEL_FILE_NAMES name, or None for one
        with no kernel files); kernel files of another precision are removed."""
        if dtype not in _kernel_names():
            dtype = None
        if dtype == self.kernel_dtype:
            return
        self.kernel_dtype = dtype
        for p in self._kernel_files():
            if dtype is None or not p.endswith(f".{dtype}{W.KERNEL_EXT}"):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def _drop_kernels(self, expert_id: str) -> None:
        for dt in _kernel_names():
            try:
                os.remove(self.kernel_path(expert_id, dt))
            except OSError:
                pass

    def blob(self, expert_id: str) -> bytes:
        """The canonical expert file bytes, for a transfer: the file itself when it holds the current
        weights, else the weights in RAM written out."""
        if self.on_disk(expert_id) and expert_id not in self.dirty:
            return bytes(W.read_bytes(self.path(expert_id)))
        return W.expert_bytes(self.get_raw(expert_id))

    def on_disk(self, expert_id: str) -> bool:
        return os.path.exists(self.path(expert_id))

    def resident(self) -> list[str]:
        with self._lock:
            return list(self.cache)

    def get(self, expert_id: str) -> dict:
        with self._lock:
            if expert_id in self.cache:
                self.cache.move_to_end(expert_id)
                self.hits += 1
                return self.cache[expert_id]
            self.misses += 1
        if self.on_disk(expert_id):
            with self._lock:
                self._demand += 1
            try:
                return self._page_in(expert_id)
            finally:
                with self._lock:
                    self._demand -= 1
        if self.loader is not None:
            weights = self.loader(expert_id)
            if self.check is not None:
                self.check(expert_id, weights)
            return self.put(expert_id, weights, dirty=True)                 # never persisted yet
        raise FileNotFoundError(self.path(expert_id))

    # -- performance workstream: kernel files -------------------------------------------

    def _read(self, expert_id: str) -> dict:
        """FP16 weights from this node's expert file, after `check` passed on its raw bytes."""
        tag = self.tag(expert_id)
        buf = W.read_bytes(self.path(expert_id))
        if self.check is not None:
            self.check(expert_id, buf)                                      # before any tensor is built
            self._checked[expert_id] = tag
        return W.parse_expert(buf)

    def _kernel(self, expert_id: str, tag):
        """A kernel from a kernel file when one is current for the expert file (`tag`): this node's
        own, else the model's shipped one; None to build from the expert file."""
        dt = self.kernel_dtype
        if not (self.kernel_files and dt and self.prepare is not None and tag is not None):
            return None
        kp = self.kernel_path(expert_id, dt)
        if os.path.exists(kp):
            k = self._open_kernel(expert_id, kp, dt, tag, own=True)
            if k is not None:
                return k
        sp = self.source_kernel(expert_id, dt) if self.source_kernel is not None else None
        if sp and os.path.exists(sp):
            return self._open_kernel(expert_id, sp, dt, tag, own=False)
        return None

    def _open_kernel(self, expert_id: str, kp: str, dt: str, tag, own: bool):
        """The kernel in file `kp`, or None when it is stale, malformed or refused. A file of this
        node's that fails is removed (the next build writes a fresh one); a shipped file is left alone."""
        from .kernels import DTYPES, ExpertKernel
        try:
            buf = W.read_bytes(kp)
            t, meta = W.decode(buf)
            if meta.get("format") != W.KERNEL_FORMAT or meta.get("dtype") != dt:
                raise W.WeightsError("not a kernel file at this precision")
            if "src_digest" in meta:                               # shipped with the model
                if str(tag[1]) != meta.get("src_size"):
                    raise W.WeightsError("built from another expert file")
                if self.check is not None:
                    if self.check_kernel is None:
                        raise W.WeightsError("no way to check a shipped kernel file")
                    self.check_kernel(expert_id, buf, meta)
            else:                                                  # this node's own
                if not own or meta.get("source") != _tag_str(tag):
                    raise W.WeightsError("stale")
                if self.check is not None and self._checked.get(expert_id) != tag:
                    self.check(expert_id, W.read_bytes(self.path(expert_id)))
                    self._checked[expert_id] = tag
            k = ExpertKernel.from_tensors(t, DTYPES[dt], int(meta.get("ffn", "0")))
        except (W.WeightsError, ValueError, OSError) as e:
            if own:
                try:
                    os.remove(kp)
                except OSError:
                    pass
            else:
                log.debug("shipped kernel file for %s not used: %s", expert_id, e)
            return None
        self.kernel_reads += 1
        return k

    def _save_kernel(self, expert_id: str, k, tag) -> None:
        """Queue the kernel file for a kernel built from its expert file for the second time in this
        process: an expert that misses again is worth a file, one that stays in RAM never costs the disk
        space. Written off the miss path (a 30 MB write would double that miss); at most a few wait,
        others are skipped and written on a later miss."""
        dt = self.kernel_dtype
        if not (self.kernel_files and dt and tag is not None and hasattr(k, "tensors")):
            return
        from .kernels import DTYPES, is_ggml
        if getattr(k, "dtype", None) != DTYPES[dt]:
            return
        with self._lock:
            # quantizing to a ggml format costs far more than the write: keep it from the first build
            if expert_id not in self._built and not is_ggml(dt):
                self._built.add(expert_id)
                return
            if expert_id in self._pending or len(self._pending) >= 4:
                return
            self._pending.add(expert_id)
            if self._writer is None:
                from concurrent.futures import ThreadPoolExecutor
                self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kernel-file")
        self._writer.submit(self._write_kernel, expert_id, k, dt, tag)

    def _write_kernel(self, expert_id: str, k, dt: str, tag) -> None:
        try:
            # Still the same expert file and precision? (A move or a drop may have happened meanwhile;
            # a kernel file that slips through is stale by its source tag and removed when read.)
            if self.tag(expert_id) == tag and self.kernel_dtype == dt:
                W.write_kernel(self.kernel_path(expert_id, dt), k.tensors(),
                               {"dtype": dt, "ffn": str(k.ffn), "source": _tag_str(tag)})
                self.kernel_writes += 1
        except OSError as e:                     # a full disk costs speed, not correctness
            log.warning("kernel file for %s not written: %s", expert_id, e)
        finally:
            with self._lock:
                self._pending.discard(expert_id)

    def flush_kernel_files(self) -> None:
        """Wait for queued kernel-file writes (tests, benchmarks, shutdown)."""
        w = self._writer
        if w is not None:
            w.submit(lambda: None).result()

    def _page_in(self, expert_id: str, warm: bool = False):
        """Load an expert from this node's files into the cache: a current kernel file when there is
        one, else the expert file (checked, then built, and the kernel file written for the next miss)."""
        tag = self.tag(expert_id)
        k = self._kernel(expert_id, tag)
        if k is not None:
            return self.put(expert_id, k, dirty=False, warm=warm)
        buf = W.read_bytes(self.path(expert_id))
        if self.check is not None and self._checked.get(expert_id) != tag:
            self.check(expert_id, buf)
            self._checked[expert_id] = tag
        weights = W.parse_expert(buf)
        if not self.keep_fp16 and not W.stored_format(weights):
            weights = {k: v.float() for k, v in weights.items()}
        out = self.put(expert_id, weights, dirty=False, warm=warm)
        self._save_kernel(expert_id, out, tag)
        return out

    WARM_YIELD_S = 2.0          # how long a guess waits for misses to finish before it is dropped

    def _room(self, expert_id: str) -> bool:
        """Room for this expert without evicting anything, counting guesses still reading (lock held)."""
        used = len(self.cache) if self.weigh is None else self._units
        queued = sum(self._weight(e) for e in self._warming)
        return used + queued + self._weight(expert_id) <= self.max_experts + 1e-9

    def warm(self, expert_id: str) -> bool:
        """Load an absent expert from disk without counting a hit or miss (token-route warming,
        tokenroutes.py). True if loaded. A guess never evicts and never competes with a miss: it
        waits while a miss is reading from disk (up to WARM_YIELD_S, then gives up), and it is
        dropped when the cache has no free room, counting other guesses still reading."""
        deadline = time.monotonic() + self.WARM_YIELD_S
        while True:
            with self._lock:
                if expert_id in self.cache or expert_id in self._warming:
                    return False
                if not self._room(expert_id):
                    self.warm_drops += 1
                    return False
                if not self._demand:
                    self._warming.add(expert_id)
                    break
            if time.monotonic() >= deadline:
                with self._lock:
                    self.warm_drops += 1
                return False
            time.sleep(0.002)
        try:
            if not self.on_disk(expert_id):
                return False
            self._page_in(expert_id, warm=True)
            with self._lock:
                loaded = expert_id in self.cache
                if loaded:
                    self.warms += 1
            return loaded
        finally:
            with self._lock:
                self._warming.discard(expert_id)

    def get_raw(self, expert_id: str) -> dict:
        """Exact {gate, up, down} for checksums and transfers. A lossy kernel (BF16, INT8) can't give
        them back, so they come from the expert file, which put() wrote before keeping the kernel."""
        w = self.get(expert_id)
        if getattr(w, "exact", True):
            return _raw(w)
        if self.on_disk(expert_id):
            return self._read(expert_id)
        if self.loader is not None:
            return self.loader(expert_id)
        raise FileNotFoundError(self.path(expert_id))

    def put(self, expert_id: str, weights: dict, dirty: bool = True, warm: bool = False):
        if self.prepare is not None and isinstance(weights, dict):
            raw = weights
            weights = self.prepare(weights)
            if dirty and not getattr(weights, "exact", True):
                # The kernel is lossy: save the exact weights now, while we still have them.
                W.write_expert(self.path(expert_id), raw)
                dirty = False
        if self.swiglu_limit is not None and hasattr(weights, "limit"):
            weights.limit = self.swiglu_limit(expert_id)
        with self._lock:
            if warm:                               # a guess: never evicts, never replaces
                if expert_id in self.cache:
                    return self.cache[expert_id]
                used = len(self.cache) if self.weigh is None else self._units
                if used + self._weight(expert_id) > self.max_experts + 1e-9:
                    self.warm_drops += 1
                    return weights
            if expert_id not in self.cache:
                self._units += self._weight(expert_id)
            self.cache[expert_id] = weights
            self.cache.move_to_end(expert_id)
            if dirty:
                self.dirty.add(expert_id)
            self._evict_if_needed()
        return weights

    def pin(self, expert_id: str) -> None:
        with self._lock:
            self.pinned[expert_id] = self.pinned.get(expert_id, 0) + 1

    def unpin(self, expert_id: str) -> None:
        with self._lock:
            n = self.pinned.get(expert_id, 0) - 1
            if n <= 0:
                self.pinned.pop(expert_id, None)
            else:
                self.pinned[expert_id] = n

    def _evict_if_needed(self) -> None:
        while (len(self.cache) if self.weigh is None else self._units) > self.max_experts + 1e-9:
            victim = next((k for k in self.cache if k not in self.pinned), None)
            if victim is None:
                return                      # everything pinned: allow temporary overflow
            self._evict(victim)

    def _evict(self, victim: str) -> None:
        weights = self.cache.pop(victim)
        self._units -= self._weight(victim)
        if victim in self.dirty:
            W.write_expert(self.path(victim), _raw(weights))
            self.dirty.discard(victim)
        self.evictions += 1
        if self.on_evict:
            self.on_evict(victim)

    def flush_all(self) -> int:
        """Hibernation: commit everything to NVMe and empty RAM."""
        with self._lock:
            victims = [k for k in self.cache if k not in self.pinned]
            for v in victims:
                self._evict(v)
            return len(victims)

    def drop(self, expert_id: str, delete_file: bool = False) -> None:
        with self._lock:
            if self.cache.pop(expert_id, None) is not None:
                self._units -= self._weight(expert_id)
            self.dirty.discard(expert_id)
            if delete_file:                      # (a kept file stays checked: its identity says if it changes)
                self._checked.pop(expert_id, None)
        if delete_file:
            self._drop_kernels(expert_id)
            if self.on_disk(expert_id):
                os.remove(self.path(expert_id))

    def resize(self, max_experts: int) -> None:
        with self._lock:
            self.max_experts = max(1, max_experts)
            self._evict_if_needed()


def _raw(w):
    return w.raw() if hasattr(w, "raw") else w


def _kernel_names() -> tuple:
    from .kernels import KERNEL_FILE_NAMES
    return KERNEL_FILE_NAMES


def _tag_str(tag) -> str:
    return "-".join(map(str, tag)) if tag else ""
