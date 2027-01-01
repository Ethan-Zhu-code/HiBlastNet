"""Build the optional SegMAN-S CUDA scan in an isolated Linux directory.

Use the kernels from yunxiangfu2001/SegMAN at the revision in docs/training.md.
This script uses the local PyTorch build toolchain and never installs a package.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Root of a local SegMAN checkout")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the compiled extension")
    parser.add_argument("--compat-libstdcxx", action="store_true",
                        help="Build with GCC 13 for hosts lacking GLIBCXX_3.4.32")
    args = parser.parse_args()
    src = args.source.resolve() / "kernels/selective_scan/csrc/selective_scan"
    sources = [src / "cusoflex" / name for name in (
        "selective_scan_oflex.cpp", "selective_scan_core_fwd.cu", "selective_scan_core_bwd.cu"
    )]
    if not all(path.is_file() for path in sources):
        parser.error(f"Missing SegMAN oflex sources in {src}")
    dest = args.output.resolve() / "selective_scan_cuda_oflex.so"
    if dest.exists():
        parser.error(f"Refusing to overwrite {dest}")

    from torch.utils.cpp_extension import load

    os.environ.setdefault("MAX_JOBS", "2")
    cflags = ["-O3", "-std=c++17"]
    nvflags = cflags + [
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
        "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math", "--threads", "2",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="oflex_") as work:
        if args.compat_libstdcxx:
            # Select the older iostream initialization path in the GCC headers.
            header = Path(work) / "compat.h"
            header.write_text("#include <bits/c++config.h>\n"
                              "#undef _GLIBCXX_USE_INIT_PRIORITY_ATTRIBUTE\n"
                              "#define _GLIBCXX_USE_INIT_PRIORITY_ATTRIBUTE 0\n")
            cflags[:0] = ["-include", str(header)]
            nvflags[:0] = ["--pre-include", str(header)]
        extension = load(
            name=dest.stem, sources=[str(p) for p in sources], build_directory=work,
            extra_include_paths=[str(src)], extra_cflags=cflags, extra_cuda_cflags=nvflags,
            verbose=True,
        )
        if not all(hasattr(extension, name) for name in ("fwd", "bwd")):
            raise RuntimeError("The extension must export fwd and bwd")
        with open(extension.__file__, "rb") as src_file, dest.open("xb") as out:
            shutil.copyfileobj(src_file, out)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)


if __name__ == "__main__":
    main()
