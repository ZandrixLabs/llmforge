"""Optional fused 4-bit dequantize-and-matmul kernel for CPU decode.

The eager quantized path materializes a full float weight on every
forward (``dequantize_packed`` then matmul). Measured on the test VM
that dequantization costs far more than the matmul itself, which is
why ``bits=4`` used to run slower than bf16 despite reading a quarter
of the bytes. This module builds a small C++ kernel (AVX-512 VNNI
``vpdpbusd`` integer dot product over the packed 4-bit codes, the
same pattern llama.cpp uses for its quantized CPU kernels) through
torch's JIT extension loader, and ``QuantizedLinear`` uses it when it
is available.

Honest limits, stated plainly:

- It needs a C++ compiler and ninja on the machine, an x86-64 CPU
  with AVX-512BW + AVX-512 VNNI, and write access to a cache
  directory. When any of that is missing the build is skipped, the
  reason is recorded in ``kernel_status()``, and the eager path runs
  exactly as before. Nothing silently changes numerics class: the
  kernel quantizes activations per group to int8 (W4A8), so results
  differ slightly from the eager W4 path, the same way quantization
  itself is lossy versus bf16.
- Only ``bits=4``, ``group_size=64``, CPU tensors. Everything else
  keeps the eager path.
- Set ``LLMFORGE_NO_FAST_KERNEL=1`` to disable it entirely.

The build happens once, on first use, and is cached under
``~/.cache/llmforge/torch-extensions`` (override with
``LLMFORGE_KERNEL_CACHE``).
"""

import os
import platform
import shutil
import threading

_KERNEL_SRC = r"""
#include <torch/extension.h>
#include <immintrin.h>
#include <cstdint>
#include <cmath>
#include <vector>

// y[m,n] = sum_k x[m,k] * (q[n,k]*scale[n,g] + min[n,g]), g = k/64.
// Activations are quantized per group to int8 so the inner product
// is one vpdpbusd (u8 codes x s8 activations -> s32) per group.
torch::Tensor qlinear4(torch::Tensor x, torch::Tensor packed,
                       torch::Tensor scales, torch::Tensor mins,
                       int64_t in_f) {
  const int64_t M = x.size(0), N = packed.size(0), K = in_f;
  const int64_t G = scales.size(1);
  auto xf = x.to(torch::kFloat32).contiguous();
  auto y = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kFloat32));
  const float* xp = xf.data_ptr<float>();
  float* yp = y.data_ptr<float>();
  const uint8_t* pp = packed.data_ptr<uint8_t>();
  const at::Half* sp = scales.data_ptr<at::Half>();
  const at::Half* mp = mins.data_ptr<at::Half>();
  const int64_t packed_in = packed.size(1);

  // Pre-quantize activations per (m, group). Codes are stored two
  // per byte, low nibble first, so the unpacked code order is
  // [even positions, odd positions]; activations are permuted to
  // match once here instead of interleaving codes per row.
  std::vector<int8_t> xq(M * G * 64);
  std::vector<float> xs(M * G), xsum(M * G);
  for (int64_t m = 0; m < M; m++) {
    for (int64_t g = 0; g < G; g++) {
      float mx = 0.f, sum = 0.f;
      const int64_t k0 = g * 64, k1 = std::min(k0 + 64, K);
      for (int64_t k = k0; k < k1; k++) {
        float v = xp[m * K + k];
        mx = std::max(mx, std::fabs(v));
        sum += v;
      }
      const float sc = mx > 0 ? mx / 127.f : 1.f;
      xs[m * G + g] = sc;
      xsum[m * G + g] = sum;
      for (int64_t i = 0; i < 64; i++) {
        const int64_t k = k0 + i;
        const float v = k < k1 ? xp[m * K + k] : 0.f;
        xq[(m * G + g) * 64 + ((i & 1) ? 32 + i / 2 : i / 2)] =
            (int8_t)std::lround(v / sc);
      }
    }
  }

  #pragma omp parallel for schedule(static)
  for (int64_t n = 0; n < N; n++) {
    for (int64_t m = 0; m < M; m++) {
      float acc = 0.f;
      for (int64_t g = 0; g < G; g++) {
        const uint8_t* srcp = pp + n * packed_in + g * 32;
        __m256i bytes = _mm256_loadu_si256((const __m256i*)srcp);
        __m256i lo = _mm256_and_si256(bytes, _mm256_set1_epi8(0x0F));
        __m256i hi = _mm256_and_si256(
            _mm256_srli_epi16(bytes, 4), _mm256_set1_epi8(0x0F));
        __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        __m512i xv = _mm512_loadu_si512(xq.data() + (m * G + g) * 64);
        __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, xv);
        const int32_t d = _mm512_reduce_add_epi32(dot);
        const float s = (float)sp[n * G + g];
        const float mn = (float)mp[n * G + g];
        acc += s * xs[m * G + g] * (float)d + mn * xsum[m * G + g];
      }
      yp[m * N + n] = acc;
    }
  }
  return y;
}
"""

_lock = threading.Lock()
_state = {"tried": False, "module": None, "reason": "not built yet"}


def _cpu_supports():
    if platform.machine() not in ("x86_64", "AMD64"):
        return False, f"machine {platform.machine()} is not x86-64"
    try:
        with open("/proc/cpuinfo") as fh:
            flags = fh.read()
    except OSError:
        return False, "cannot read /proc/cpuinfo to check AVX-512 VNNI"
    for flag in ("avx512bw", "avx512_vnni"):
        if flag not in flags:
            return False, f"CPU lacks {flag}"
    return True, ""


def _build():
    if os.environ.get("LLMFORGE_NO_FAST_KERNEL"):
        return None, "disabled by LLMFORGE_NO_FAST_KERNEL"
    ok, reason = _cpu_supports()
    if not ok:
        return None, reason
    if not (shutil.which("c++") or shutil.which("g++")):
        return None, "no C++ compiler on PATH"
    if not shutil.which("ninja"):
        return None, "ninja not on PATH (torch JIT extensions need it)"
    try:
        import torch
        from torch.utils.cpp_extension import load_inline
    except ImportError as exc:
        return None, f"torch unavailable: {exc}"
    cache = os.environ.get(
        "LLMFORGE_KERNEL_CACHE",
        os.path.join(os.path.expanduser("~/.cache/llmforge"),
                     "torch-extensions"),
    )
    os.makedirs(cache, exist_ok=True)
    previous = os.environ.get("TORCH_EXTENSIONS_DIR")
    os.environ["TORCH_EXTENSIONS_DIR"] = cache
    try:
        module = load_inline(
            name="llmforge_qkernel4",
            cpp_sources=_KERNEL_SRC,
            functions=["qlinear4"],
            extra_cflags=["-O3", "-march=native", "-fopenmp"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    except Exception as exc:  # build failure must not break inference
        return None, f"kernel build failed: {type(exc).__name__}: {exc}"
    finally:
        if previous is None:
            os.environ.pop("TORCH_EXTENSIONS_DIR", None)
        else:
            os.environ["TORCH_EXTENSIONS_DIR"] = previous
    return module, "built"


def fast_kernel():
    """Return the built kernel module, or None (eager path then runs)."""
    with _lock:
        if not _state["tried"]:
            _state["tried"] = True
            _state["module"], _state["reason"] = _build()
        return _state["module"]


def kernel_status():
    """Why the fast kernel is or is not in use, for doctor/reporting."""
    with _lock:
        if not _state["tried"]:
            return "not built yet (builds on first bits=4 CPU forward)"
        if _state["module"] is not None:
            return "available (AVX-512 VNNI fused 4-bit kernel)"
        return f"unavailable: {_state['reason']}; eager dequantize path in use"


def qlinear4(x, packed, scales, mins, in_features):
    """Fused 4-bit linear for 2D ``x``; caller checked availability."""
    module = fast_kernel()
    if module is None:
        raise RuntimeError(f"fast kernel {kernel_status()}")
    return module.qlinear4(
        x.float(), packed.contiguous(), scales.contiguous(),
        mins.contiguous(), in_features,
    )
