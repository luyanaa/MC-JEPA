"""Build a symbol-major contiguous mirror from a v4 mmap prefix in ONE sequential streaming pass.

Why single-pass: v4 grids are ``[K, S, B]`` block-major. Scanning per-symbol slices over all time triggers Linux
128 KiB readahead amplification on small strided preads (~15 TB of physical reads for 68 GiB data) plus repeated
``msync`` stalls. Instead we read whole ``[K_chunk, S, B]`` blocks sequentially (~177 MB contiguous per feature
per chunk), transpose in RAM (~1.8 GB peak RSS), and ``pwrite`` 10 MB contiguous symbol-group slices into
standard C-contiguous ``[S, T, F]`` ``ohlcv.npy`` and ``[S, T]`` ``valid.npy`` files. Resume is by time chunk.

Usage:
    PYTHONPATH=. python -m tools.build_symbol_major_mirror \
        --prefix /content/mcjepa_data/mmap-v4/all-ohlcv \
        --out-dir /content/mcjepa_data/symmajor --time-chunk 8192 --write-symbols 64
"""

from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

import click
import numpy as np
from numpy.lib.format import open_memmap

from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4, data_file_path
from mc_jepa.datasets.v4.symbol_major import MIRROR_META_NAME


def _header_size(path: Path) -> int:
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic[:6] == b"\x93NUMPY", path
        major = magic[6]
        hlen = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
        return (8 + 2 if major == 1 else 8 + 4) + hlen


def _pwrite_all(fd: int, view: memoryview, offset: int) -> None:
    total = len(view)
    done = 0
    while done < total:
        n = os.pwrite(fd, view[done:], offset + done)
        if n <= 0:
            raise IOError(f"short pwrite at {offset + done}: {done}/{total}")
        done += n


def _pread_into(fd: int, arr: np.ndarray, offset: int) -> None:
    view = memoryview(arr).cast("B")
    total = view.nbytes
    done = 0
    while done < total:
        chunk = os.pread(fd, total - done, offset + done)
        if not chunk:
            raise IOError(f"short pread at {offset + done}: {done}/{total} bytes")
        view[done : done + len(chunk)] = chunk
        done += len(chunk)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


@click.command()
@click.option("--prefix", required=True, help="v4 dataset prefix (without .bin/.idx)")
@click.option("--out-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--time-chunk", default=8192, show_default=True, help="timestamps per sequential transpose chunk")
@click.option("--write-symbols", default=64, show_default=True, help="symbols grouped per ~10 MB pwrite")
def main(prefix: str, out_dir: Path, time_chunk: int, write_symbols: int) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    d = MMapIndexedDatasetV4(prefix)
    S, T, B = d.num_symbols, d.num_timestamps, d.block_size
    names = list(d.feature_names)  # e.g. open, high, low, close, volume
    F = len(names)
    time_chunk = max(B, (time_chunk // B) * B)
    T_pad = ((T + B - 1) // B) * B
    K_pad = T_pad // B
    sig = f"{prefix}:{os.stat(data_file_path(prefix)).st_size}:{S}:{T}:{names}:{time_chunk}"

    prog_path = out_dir / "mirror_progress.json"
    meta_path = out_dir / MIRROR_META_NAME
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    next_t = int(prog.get("next_t", 0)) if prog.get("sig") == sig else 0
    if next_t >= T and meta_path.exists():
        print(f"[mirror] already complete ({next_t}/{T} timestamps)")
        return
    resume = 0 < next_t < T

    (out_dir / "symbols.json").write_text(json.dumps(list(d.symbols)))
    if not (out_dir / "timeline.npy").exists():
        np.save(out_dir / "timeline.npy", np.asarray(d.timeline))

    ohlcv_path = out_dir / "ohlcv.npy"
    valid_path = out_dir / "valid.npy"
    if not resume:
        for p in (ohlcv_path, valid_path):
            # preallocate to exact final size via sparse truncate (no touching all pages)
            m = open_memmap(str(p), mode="w+", dtype=np.float32 if p == ohlcv_path else np.uint8,
                            shape=(S, T, F) if p == ohlcv_path else (S, T))
            del m
    meta = {
        "source_prefix": prefix,
        "num_symbols": S,
        "num_timestamps": T,
        "feature_names": names,
        "dtype": "float32",
        "layout": "[S, T, F] C-contiguous",
    }
    _atomic_json(meta_path, meta)
    _atomic_json(prog_path, {"sig": sig, "next_t": next_t})

    hdr_o, hdr_v = _header_size(ohlcv_path), _header_size(valid_path)
    row_o_bytes, row_v_bytes = T * F * 4, T
    in_fd = os.open(data_file_path(prefix), os.O_RDONLY)
    out_o_fd = os.open(ohlcv_path, os.O_WRONLY)
    out_v_fd = os.open(valid_path, os.O_WRONLY)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
        os.posix_fadvise(in_fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)

    grid_info = {name: d._grids[name] for name in names}  # name -> (dtype, byte_offset)
    v_dtype, v_offset = d._grids["valid"]
    v_item = np.dtype(v_dtype).itemsize
    B_kbytes = S * B  # elements per block-row

    for tc0 in range(next_t, T_pad, time_chunk):
        k0, k1 = tc0 // B, min(K_pad, (tc0 + time_chunk) // B)
        n_k = k1 - k0
        t0, t1_real = tc0, min(T_pad, tc0 + n_k * B)
        n_t_pad = n_k * B
        # read full contiguous block-rows [n_k, S, B] per feature (one big contiguous pread per feature!)
        sym_block = np.empty((S, n_t_pad, F), dtype=np.float32)  # [S, T_chunk, F] transposed target
        for fi, name in enumerate(names):
            dt, goff = grid_info[name]
            raw_arr = np.empty((n_k, S, B), dtype=dt)
            _pread_into(in_fd, raw_arr, goff + k0 * B_kbytes * np.dtype(dt).itemsize)
            sym_block[:, :, fi] = raw_arr.transpose(1, 0, 2).reshape(S, n_t_pad)
            del raw_arr
        # write contiguous slices per symbol group via pwrite
        ws = max(1, write_symbols)
        for s0 in range(0, S, ws):
            s1 = min(S, s0 + ws)
            sub = np.ascontiguousarray(sym_block[s0:s1])  # contiguous [ws, n_t_pad, F]
            # row offsets for each symbol s in [s0, s1): byte pos = hdr_o + s*row_o_bytes + t0*F*4
            # write each symbol's [t0:t1] slice contiguously (n_t_pad*F*4 ~ 640 KB contiguous pwrite)
            for si, s in enumerate(range(s0, s1)):
                off = hdr_o + s * row_o_bytes + t0 * F * 4
                nbytes = min(t1_real, T) - t0
                if nbytes > 0:
                    view = memoryview(sub[si].view(np.uint8))[: nbytes * F * 4]
                    _pwrite_all(out_o_fd, view, off)
        # valid mask [n_k, S, B] -> [S, n_t_pad]
        vraw = np.empty((n_k, S, B), dtype=v_dtype)
        _pread_into(in_fd, vraw, v_offset + k0 * B_kbytes * v_item)
        vsym = np.ascontiguousarray(vraw.transpose(1, 0, 2).reshape(S, n_t_pad))  # [S, n_t_pad]
        del vraw
        for s in range(S):
            nbytes = min(t1_real, T) - t0
            if nbytes > 0:
                _pwrite_all(out_v_fd, memoryview(vsym[s].view(np.uint8))[:nbytes], hdr_v + s * row_v_bytes + t0)
        del vsym, sym_block

        # evict clean source pages from page cache to keep RAM flat
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            for name in names:
                dt, goff = grid_info[name]
                os.posix_fadvise(in_fd, goff + k0 * B_kbytes * np.dtype(dt).itemsize, n_k * B_kbytes * np.dtype(dt).itemsize, os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(in_fd, v_offset + k0 * B_kbytes * v_item, n_k * B_kbytes * v_item, os.POSIX_FADV_DONTNEED)

        done_t = min(tc0 + time_chunk, T)
        _atomic_json(prog_path, {"sig": sig, "next_t": done_t})
        el = time.time() - t_start
        print(f"[mirror] t {done_t}/{T} timestamps, elapsed {el/60:.2f} min", flush=True)

    os.fsync(out_o_fd)
    os.fsync(out_v_fd)
    os.close(in_fd)
    os.close(out_o_fd)
    os.close(out_v_fd)
    _atomic_json(prog_path, {"sig": sig, "next_t": T, "complete": True})
    print(f"[mirror] COMPLETE in {(time.time()-t_start)/60:.2f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
