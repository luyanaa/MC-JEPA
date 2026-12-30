"""Build a symbol-major contiguous mirror from a v4 mmap prefix (sequential pread + fadvise, resumable).

Usage:
    PYTHONPATH=. python -m tools.build_symbol_major_mirror \
        --prefix /content/mcjepa_data/mmap-v4/all-ohlcv \
        --out-dir /content/mcjepa_data/symmajor --chunk-symbols 384
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import click
import numpy as np
from numpy.lib.format import open_memmap

from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4, data_file_path
from mc_jepa.datasets.v4.symbol_major import MIRROR_META_NAME


def _read_into(fd: int, out: np.ndarray, offset: int) -> None:
    """Fill contiguous numpy array ``out`` using a single ``os.pread`` (loop on short reads)."""
    view = memoryview(out).cast("B")
    total = view.nbytes
    got = 0
    while got < total:
        chunk = os.pread(fd, total - got, offset + got)
        if not chunk:
            raise IOError(f"short pread at {offset + got}: got {got}/{total} bytes")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


@click.command()
@click.option("--prefix", required=True, help="v4 dataset prefix (without .bin/.idx)")
@click.option("--out-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--chunk-symbols", default=384, show_default=True, help="symbols transposed in RAM per pass")
@click.option("--time-chunk", default=8192, show_default=True, help="timestamps read per inner loop")
def main(prefix: str, out_dir: Path, chunk_symbols: int, time_chunk: int) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    d = MMapIndexedDatasetV4(prefix)
    S, T, B = d.num_symbols, d.num_timestamps, d.block_size
    names = list(d.feature_names)  # open, high, low, close, volume
    F = len(names)
    T_pad = ((T + B - 1) // B) * B
    time_chunk = max(B, (time_chunk // B) * B)  # keep chunk boundaries block-aligned
    sig = f"{prefix}:{os.stat(data_file_path(prefix)).st_size}:{S}:{T}:{names}"

    prog_path = out_dir / "mirror_progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    next_s0 = int(prog.get("next_s0", 0)) if prog.get("sig") == sig else 0
    if next_s0 and (out_dir / MIRROR_META_NAME).exists():
        print(f"[mirror] already complete ({next_s0}/{S})")
        return
    resume = 0 < next_s0 < S

    (out_dir / "symbols.json").write_text(json.dumps(list(d.symbols)))
    if not (out_dir / "timeline.npy").exists():
        np.save(out_dir / "timeline.npy", np.asarray(d.timeline))

    ohlcv_path = out_dir / "ohlcv.npy"
    valid_path = out_dir / "valid.npy"
    ohlcv_mm = open_memmap(str(ohlcv_path), mode="r+" if resume else "w+", dtype=np.float32, shape=(S, T, F))
    valid_mm = open_memmap(str(valid_path), mode="r+" if resume else "w+", dtype=np.uint8, shape=(S, T))

    meta = {
        "source_prefix": prefix,
        "num_symbols": S,
        "num_timestamps": T,
        "feature_names": names,
        "dtype": "float32",
        "layout": "[S, T, F] C-contiguous",
    }
    _atomic_json(out_dir / MIRROR_META_NAME, meta)

    fd = os.open(data_file_path(prefix), os.O_RDONLY)
    # grid byte offsets from d._grids (authoritative layout offsets)
    grid_info = {name: d._grids[name] for name in names}  # name -> (dtype, byte_offset)
    v_dtype, v_offset = d._grids["valid"]
    grid_bytes_block = S * B
    for s0 in range(next_s0, S, chunk_symbols):
        s1 = min(s0 + chunk_symbols, S)
        sc = s1 - s0
        buf = np.zeros((sc, T_pad, F), dtype=np.float32)
        vbuf = np.zeros((sc, T_pad), dtype=np.uint8)
        for tc0 in range(0, T_pad, time_chunk):
            tc1 = min(tc0 + time_chunk, T_pad)
            k0 = tc0 // B
            k1 = min(tc1 // B, T_pad // B)
            n_k = k1 - k0
            if n_k <= 0:
                continue
            for fi, name in enumerate(names):
                dt, goff = grid_info[name]
                itemsize = np.dtype(dt).itemsize
                blk = np.empty((n_k, sc, B), dtype=dt)
                for k in range(k0, k1):
                    boff = goff + (k * grid_bytes_block + s0 * B) * itemsize
                    _read_into(fd, blk[k - k0], boff)
                buf[:, tc0 : k1 * B, fi] = blk.transpose(1, 0, 2).reshape(sc, n_k * B)
            vblk = np.empty((n_k, sc, B), dtype=v_dtype)
            for k in range(k0, k1):
                boff = v_offset + (k * grid_bytes_block + s0 * B) * np.dtype(v_dtype).itemsize
                _read_into(fd, vblk[k - k0], boff)
            vbuf[:, tc0 : k1 * B] = vblk.transpose(1, 0, 2).reshape(sc, n_k * B)
            # Drop clean pages we just read from kernel page cache so RAM stays bounded
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        ohlcv_mm[s0:s1] = buf[:, :T]
        valid_mm[s0:s1] = vbuf[:, :T]
        ohlcv_mm.flush()
        valid_mm.flush()
        del buf, vbuf
        _atomic_json(prog_path, {"sig": sig, "next_s0": s1})
        el = time.time() - t_start
        print(f"[mirror] symbols {s1}/{S} done, elapsed {el/60:.1f} min", flush=True)

    os.close(fd)
    _atomic_json(prog_path, {"sig": sig, "next_s0": S, "complete": True})
    print(f"[mirror] COMPLETE in {(time.time()-t_start)/60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
