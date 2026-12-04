"""Validated spatial detail controls: luminance USM sharpening, edge masking, and noise reduction."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
import math
import numpy as np

from .scratch import Scratch

DETAIL_HALO_PX = 20


@dataclass(frozen=True)
class DetailControls:
    sharpening: float = 0.0
    masking: float = 0.0
    luminance_nr: float = 0.0
    chroma_nr: float = 0.0

    def __post_init__(self) -> None:
        for name in ("sharpening", "masking", "luminance_nr", "chroma_nr"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 100.0
            ):
                raise ValueError(f"{name} must be finite and between 0 and 100.")
            object.__setattr__(self, name, float(value))

    @property
    def active(self) -> bool:
        return bool(self.sharpening or self.luminance_nr or self.chroma_nr)

    def to_dict(self) -> dict[str, float]:
        return {
            "sharpening": self.sharpening,
            "masking": self.masking,
            "luminance_nr": self.luminance_nr,
            "chroma_nr": self.chroma_nr,
        }

    @classmethod
    def from_dict(cls, value: dict) -> DetailControls:
        if not isinstance(value, dict) or set(value) != {"sharpening", "masking", "luminance_nr", "chroma_nr"}:
            raise ValueError("Unknown or missing detail parameters.")
        return cls(**value)


CAMERA_RAW_DETAIL = DetailControls(sharpening=40.0, masking=10.0, luminance_nr=0.0, chroma_nr=25.0)


def _sep_conv_3(
    plane: np.ndarray,
    *,
    scratch: Scratch | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Separable 3x3 [1, 2, 1]/4 Gaussian filter with edge-clamped boundary."""
    plane_f = np.asarray(plane, dtype=np.float32)
    hh, ww = plane_f.shape
    sc = Scratch() if scratch is None else scratch
    chunk_h = hh if ww <= 2048 else 64
    ch_max = min(hh, chunk_h)
    p = sc.get("bm_px", (ch_max, ww + 2), np.float32)
    h = sc.get("bm_py", (hh + 2, ww), np.float32)
    tmp = sc.get("dc_t", (ch_max, ww), np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        ps = p[:ch, :]
        ts = tmp[:ch, :]
        src = plane_f[y0:y1]
        ps[:, 1:-1] = src
        ps[:, 0] = src[:, 0]
        ps[:, -1] = src[:, -1]
        hs = h[1 + y0 : 1 + y1, :]
        np.multiply(ps[:, 1:-1], np.float32(2.0), out=ts)
        np.add(ps[:, :-2], ts, out=hs)
        hs += ps[:, 2:]
        hs *= np.float32(0.25)
    h[0, :] = h[1, :]
    h[-1, :] = h[-2, :]
    if out is None:
        out = np.empty((hh, ww), dtype=np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        ts = tmp[:ch, :]
        os = out[y0:y1, :]
        np.multiply(h[1 + y0 : 1 + y1, :], np.float32(2.0), out=ts)
        np.add(h[y0:y1, :], ts, out=os)
        os += h[2 + y0 : 2 + y1, :]
        os *= np.float32(0.25)
    return out


def _sep_conv_5(
    plane: np.ndarray,
    *,
    scratch: Scratch | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Separable 5x5 [1, 4, 6, 4, 1]/16 Gaussian filter with edge-clamped boundary."""
    plane_f = np.asarray(plane, dtype=np.float32)
    hh, ww = plane_f.shape
    sc = Scratch() if scratch is None else scratch
    chunk_h = hh if ww <= 2048 else 64
    ch_max = min(hh, chunk_h)
    p = sc.get("bm_px", (ch_max, ww + 4), np.float32)
    h = sc.get("bm_py", (hh + 4, ww), np.float32)
    tmp = sc.get("dc_t", (ch_max, ww), np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        ps = p[:ch, :]
        ts = tmp[:ch, :]
        src = plane_f[y0:y1]
        ps[:, 2:-2] = src
        ps[:, :2] = src[:, :1]
        ps[:, -2:] = src[:, -1:]
        hs = h[2 + y0 : 2 + y1, :]
        np.multiply(ps[:, 1:-3], np.float32(4.0), out=ts)
        np.add(ps[:, 0:-4], ts, out=hs)
        np.multiply(ps[:, 2:-2], np.float32(6.0), out=ts)
        hs += ts
        np.multiply(ps[:, 3:-1], np.float32(4.0), out=ts)
        hs += ts
        hs += ps[:, 4:]
        hs *= np.float32(1.0 / 16.0)
    h[:2, :] = h[2:3, :]
    h[-2:, :] = h[-3:-2, :]
    if out is None:
        out = np.empty((hh, ww), dtype=np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        ts = tmp[:ch, :]
        os = out[y0:y1, :]
        np.multiply(h[1 + y0 : 1 + y1, :], np.float32(4.0), out=ts)
        np.add(h[y0:y1, :], ts, out=os)
        np.multiply(h[2 + y0 : 2 + y1, :], np.float32(6.0), out=ts)
        os += ts
        np.multiply(h[3 + y0 : 3 + y1, :], np.float32(4.0), out=ts)
        os += ts
        os += h[4 + y0 : 4 + y1, :]
        os *= np.float32(1.0 / 16.0)
    return out


def _box_mean_plane(
    plane: np.ndarray,
    radius: int,
    *,
    scratch: Scratch | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Shift-invariant edge-clamped 2D box average on one (H, W) float32 plane."""
    plane_f = np.asarray(plane, dtype=np.float32)
    if radius <= 0:
        if out is None:
            return plane_f
        if out is not plane_f:
            np.copyto(out, plane_f)
        return out
    hh, ww = plane_f.shape
    k = 2 * radius + 1
    inv = np.float32(1.0 / k)
    sc = Scratch() if scratch is None else scratch
    chunk_h = hh if ww <= 2048 else 64
    ch_max = min(hh, chunk_h)
    w_pad = ww + 2 * radius
    py = sc.get("bm_py", (hh + 2 * radius, ww), np.float32)
    px = sc.get("bm_px", (ch_max, w_pad), np.float32)
    t1 = sc.get("bm_t1", (ch_max, w_pad), np.float32)
    t2 = sc.get("bm_t2", (ch_max, w_pad), np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        p = px[:ch, :]
        src = plane_f[y0:y1]
        p[:, :radius] = src[:, :1]
        p[:, radius : radius + ww] = src
        p[:, radius + ww :] = src[:, -1:]
        mid = py[radius + y0 : radius + y1, :]
        if radius == 1:
            s2 = t1[:ch, : ww + 1]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            np.add(s2[:, :ww], p[:, 2 : 2 + ww], out=mid)
        elif radius == 2:
            s2 = t1[:ch, : ww + 3]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            s4 = t2[:ch, : ww + 1]
            np.add(s2[:, :-2], s2[:, 2:], out=s4)
            np.add(s4[:, :ww], p[:, 4 : 4 + ww], out=mid)
        elif radius == 3:
            s2 = t1[:ch, : ww + 5]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            s4 = t2[:ch, : ww + 3]
            np.add(s2[:, :-2], s2[:, 2:], out=s4)
            np.add(s4[:, :ww], s2[:, 4 : 4 + ww], out=mid)
            mid += p[:, 6 : 6 + ww]
        elif radius == 4:
            s2 = t1[:ch, : ww + 7]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            s4 = t2[:ch, : ww + 5]
            np.add(s2[:, :-2], s2[:, 2:], out=s4)
            s8 = t1[:ch, : ww + 1]
            np.add(s4[:, :-4], s4[:, 4:], out=s8)
            np.add(s8[:, :ww], p[:, 8 : 8 + ww], out=mid)
        elif radius == 6:
            s2 = t1[:ch, : ww + 11]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            s4 = t2[:ch, : ww + 9]
            np.add(s2[:, :-2], s2[:, 2:], out=s4)
            s8 = t1[:ch, : ww + 5]
            np.add(s4[:, :-4], s4[:, 4:], out=s8)
            np.add(s8[:, :ww], s4[:, 8 : 8 + ww], out=mid)
            mid += p[:, 12 : 12 + ww]
        elif radius == 8:
            s2 = t1[:ch, : ww + 15]
            np.add(p[:, :-1], p[:, 1:], out=s2)
            s4 = t2[:ch, : ww + 13]
            np.add(s2[:, :-2], s2[:, 2:], out=s4)
            s8 = t1[:ch, : ww + 9]
            np.add(s4[:, :-4], s4[:, 4:], out=s8)
            np.add(s8[:, :ww], s8[:, 8 : 8 + ww], out=mid)
            mid += p[:, 16 : 16 + ww]
        else:
            cur = p
            w_cur = w_pad
            b_idx = 0
            acc_init = False
            rem = k
            off = 0
            bit = 1
            b1 = t1[:ch, :]
            b2 = t2[:ch, :]
            while rem:
                if rem & 1:
                    if not acc_init:
                        np.copyto(mid, cur[:, off : off + ww])
                        acc_init = True
                    else:
                        mid += cur[:, off : off + ww]
                    off += bit
                rem >>= 1
                if rem:
                    nxt_w = w_cur - bit
                    nxt = (b1 if b_idx == 0 else b2)[:, :nxt_w]
                    b_idx ^= 1
                    np.add(cur[:, :nxt_w], cur[:, bit : bit + nxt_w], out=nxt)
                    cur = nxt
                    w_cur = nxt_w
                    bit <<= 1
        mid *= inv
    py[:radius, :] = py[radius : radius + 1, :]
    py[radius + hh :, :] = py[radius + hh - 1 : radius + hh, :]
    if out is None:
        out = np.empty((hh, ww), dtype=np.float32)
    max_vh = ch_max + 2 * radius
    vt1 = sc.get("bm_vt1", (max_vh, ww), np.float32)
    vt2 = sc.get("bm_vt2", (max_vh, ww), np.float32)
    for y0 in range(0, hh, chunk_h):
        y1 = min(hh, y0 + chunk_h)
        ch = y1 - y0
        p = py[y0 : y0 + ch + 2 * radius, :]
        o = out[y0:y1, :]
        if radius == 1:
            s2 = vt1[: ch + 1, :]
            np.add(p[:-1], p[1:], out=s2)
            np.add(s2[:ch], p[2 : 2 + ch], out=o)
        elif radius == 2:
            s2 = vt1[: ch + 3, :]
            np.add(p[:-1], p[1:], out=s2)
            s4 = vt2[: ch + 1, :]
            np.add(s2[:-2], s2[2:], out=s4)
            np.add(s4[:ch], p[4 : 4 + ch], out=o)
        elif radius == 3:
            s2 = vt1[: ch + 5, :]
            np.add(p[:-1], p[1:], out=s2)
            s4 = vt2[: ch + 3, :]
            np.add(s2[:-2], s2[2:], out=s4)
            np.add(s4[:ch], s2[4 : 4 + ch], out=o)
            o += p[6 : 6 + ch]
        elif radius == 4:
            s2 = vt1[: ch + 7, :]
            np.add(p[:-1], p[1:], out=s2)
            s4 = vt2[: ch + 5, :]
            np.add(s2[:-2], s2[2:], out=s4)
            s8 = vt1[: ch + 1, :]
            np.add(s4[:-4], s4[4:], out=s8)
            np.add(s8[:ch], p[8 : 8 + ch], out=o)
        elif radius == 6:
            s2 = vt1[: ch + 11, :]
            np.add(p[:-1], p[1:], out=s2)
            s4 = vt2[: ch + 9, :]
            np.add(s2[:-2], s2[2:], out=s4)
            s8 = vt1[: ch + 5, :]
            np.add(s4[:-4], s4[4:], out=s8)
            np.add(s8[:ch], s4[8 : 8 + ch], out=o)
            o += p[12 : 12 + ch]
        elif radius == 8:
            s2 = vt1[: ch + 15, :]
            np.add(p[:-1], p[1:], out=s2)
            s4 = vt2[: ch + 13, :]
            np.add(s2[:-2], s2[2:], out=s4)
            s8 = vt1[: ch + 9, :]
            np.add(s4[:-4], s4[4:], out=s8)
            np.add(s8[:ch], s8[8 : 8 + ch], out=o)
            o += p[16 : 16 + ch]
        else:
            cur = p
            h_cur = ch + 2 * radius
            b_idx = 0
            acc_init = False
            rem = k
            off = 0
            bit = 1
            while rem:
                if rem & 1:
                    if not acc_init:
                        np.copyto(o, cur[off : off + ch, :])
                        acc_init = True
                    else:
                        o += cur[off : off + ch, :]
                    off += bit
                rem >>= 1
                if rem:
                    nxt_h = h_cur - bit
                    nxt = (vt1 if b_idx == 0 else vt2)[:nxt_h, :]
                    b_idx ^= 1
                    np.add(cur[:nxt_h, :], cur[bit : bit + nxt_h, :], out=nxt)
                    cur = nxt
                    h_cur = nxt_h
                    bit <<= 1
        o *= inv
    return out


def _box_mean_stack(stack: np.ndarray, radius: int, *, scratch: Scratch | None = None) -> np.ndarray:
    """Fast shift-invariant edge-clamped 2D box average on a (N, H, W) float32 stack."""
    if radius <= 0:
        return stack
    sc = Scratch() if scratch is None else scratch
    out = np.empty(stack.shape, dtype=np.float32)
    for i in range(stack.shape[0]):
        _box_mean_plane(stack[i], radius, scratch=sc, out=out[i])
    return out


def _box_mean(plane: np.ndarray, radius: int, *, scratch: Scratch | None = None) -> np.ndarray:
    return _box_mean_plane(plane, radius, scratch=scratch)


def _guided_filter_pair(
    guide: np.ndarray,
    src1: np.ndarray,
    src2: np.ndarray | None,
    radius: int,
    eps: float | np.ndarray,
    *,
    scratch: Scratch | None = None,
    guide_sq: np.ndarray | None = None,
    need_var: bool = True,
    out1: np.ndarray | None = None,
    out2: np.ndarray | None = None,
    var_out: np.ndarray | None = None,
    mean_p1_out: np.ndarray | None = None,
    mean_p2_out: np.ndarray | None = None,
    precomputed_mean_p1: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Per-plane Kaiming He guided filter for 1 or 2 targets sharing a guide (support radius = 2 * radius)."""
    hh, ww = guide.shape
    sc = Scratch() if scratch is None else scratch
    mean_i = sc.get("gf_mi", (hh, ww), np.float32)
    denom = sc.get("gf_denom", (hh, ww), np.float32)
    a1 = sc.get("gf_a", (hh, ww), np.float32)
    b1 = sc.get("gf_b", (hh, ww), np.float32)
    tmp = sc.get("gf_tmp", (hh, ww), np.float32)

    _box_mean_plane(guide, radius, scratch=sc, out=mean_i)
    if guide_sq is None:
        np.multiply(guide, guide, out=tmp)
        _box_mean_plane(tmp, radius, scratch=sc, out=denom)
    else:
        _box_mean_plane(guide_sq, radius, scratch=sc, out=denom)

    np.multiply(mean_i, mean_i, out=tmp)
    np.subtract(denom, tmp, out=tmp)
    if need_var:
        var_i = np.empty((hh, ww), dtype=np.float32) if var_out is None else var_out
        np.maximum(np.float32(0.0), tmp, out=var_i)
        np.add(var_i, eps, out=denom)
    else:
        var_i = None
        np.maximum(np.float32(0.0), tmp, out=denom)
        denom += eps
    denom += np.float32(1e-12)

    if src1 is guide and src2 is None:
        # Self-guided: cov(I, I) == mean_ii - mean_i^2 (already in tmp before clamping).
        np.divide(tmp, denom, out=a1)
        np.multiply(a1, mean_i, out=b1)
        np.subtract(mean_i, b1, out=b1)
        _box_mean_plane(a1, radius, scratch=sc, out=denom)
        _box_mean_plane(b1, radius, scratch=sc, out=tmp)
        res1 = np.empty((hh, ww), dtype=np.float32) if out1 is None else out1
        np.multiply(denom, guide, out=res1)
        res1 += tmp
        return res1, None, var_i

    def _filter_target(
        src: np.ndarray,
        target_out: np.ndarray | None,
        *,
        pre_mp: np.ndarray | None = None,
        save_mp: np.ndarray | None = None,
    ) -> np.ndarray:
        mean_p = sc.get("gf_mp", (hh, ww), np.float32)
        mean_ip = sc.get("gf_mip", (hh, ww), np.float32)
        if pre_mp is not None:
            mp = pre_mp
        elif save_mp is not None:
            _box_mean_plane(src, radius, scratch=sc, out=save_mp)
            mp = save_mp
        else:
            _box_mean_plane(src, radius, scratch=sc, out=mean_p)
            mp = mean_p
        np.multiply(guide, src, out=tmp)
        _box_mean_plane(tmp, radius, scratch=sc, out=mean_ip)
        np.multiply(mean_i, mp, out=tmp)
        np.subtract(mean_ip, tmp, out=a1)
        np.divide(a1, denom, out=a1)
        np.multiply(a1, mean_i, out=tmp)
        np.subtract(mp, tmp, out=b1)
        _box_mean_plane(a1, radius, scratch=sc, out=mean_p)
        _box_mean_plane(b1, radius, scratch=sc, out=tmp)
        res = np.empty((hh, ww), dtype=np.float32) if target_out is None else target_out
        np.multiply(mean_p, guide, out=res)
        res += tmp
        return res

    res1 = _filter_target(src1, out1, pre_mp=precomputed_mean_p1, save_mp=mean_p1_out)
    res2 = _filter_target(src2, out2, save_mp=mean_p2_out) if src2 is not None else None
    return res1, res2, var_i


def _detail_patch(
    srgb: np.ndarray,
    detail: DetailControls,
    *,
    scratch: Scratch | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply 2-scale chroma NR, shadow-adaptive luma NR, and edge-masked dual-band USM on one patch."""
    sc = Scratch() if scratch is None else scratch
    hh, ww = srgb.shape[:2]
    shape = (hh, ww)
    r = srgb[..., 0]
    g = srgb[..., 1]
    b = srgb[..., 2]
    y0 = sc.get("dp_y0", shape, np.float32)
    tmp = sc.get("dp_tmp", shape, np.float32)
    cr = sc.get("dp_cr", shape, np.float32)
    cb = sc.get("dp_cb", shape, np.float32)
    np.multiply(np.float32(0.2126), r, out=y0)
    np.multiply(np.float32(0.7152), g, out=tmp)
    y0 += tmp
    np.multiply(np.float32(0.0722), b, out=tmp)
    y0 += tmp
    np.subtract(r, y0, out=cr)
    np.subtract(b, y0, out=cb)
    y = y0

    if detail.chroma_nr > 0:
        sc_c = float(detail.chroma_nr / 100.0)
        y_guide = sc.get("dp_yg", shape, np.float32)
        y_guide_sq = sc.get("dp_ygsq", shape, np.float32)
        cr1 = sc.get("dp_cr1", shape, np.float32)
        cb1 = sc.get("dp_cb1", shape, np.float32)
        cr2 = sc.get("dp_cr2", shape, np.float32)
        cb2 = sc.get("dp_cb2", shape, np.float32)
        mcr3 = sc.get("dp_mcr", shape, np.float32)
        mcb3 = sc.get("dp_mcb", shape, np.float32)
        _sep_conv_3(y0, scratch=sc, out=y_guide)
        np.multiply(y_guide, y_guide, out=y_guide_sq)
        eps_c1 = np.float32((0.025 + 0.095 * sc_c) ** 2)
        _guided_filter_pair(
            y_guide, cr, cb, 3, eps_c1,
            scratch=sc, guide_sq=y_guide_sq, need_var=False,
            out1=cr1, out2=cb1, mean_p1_out=mcr3, mean_p2_out=mcb3,
        )

        # Pass 2: wider support handles 6-16px AHD/low-light purple-green blotches along luma edges.
        eps_c2 = np.float32((0.018 + 0.080 * sc_c) ** 2)
        _guided_filter_pair(
            y_guide, cr1, cb1, 6, eps_c2,
            scratch=sc, guide_sq=y_guide_sq, need_var=False,
            out1=cr2, out2=cb2,
        )

        sc32 = np.float32(sc_c)
        cr2 -= cr1
        cr2 *= sc32
        cr1 += cr2
        cb2 -= cb1
        cb2 *= sc32
        cb1 += cb2

        # Chroma self-guided branch protects genuine isoluminant color edges (where var(y_guide) ~ 0)
        # across the full r=6 halo without letting Pass 2 bleed color across sharp hue boundaries.
        cr_s0 = y_guide
        cb_s0 = y_guide_sq
        _sep_conv_5(cr, scratch=sc, out=cr_s0)
        _sep_conv_5(cb, scratch=sc, out=cb_s0)
        eps_iso = np.float32((0.018 + 0.024 * sc_c) ** 2)
        cr_c = cr2
        cb_c = cb2
        var_cr = sc.get("dp_vcr", shape, np.float32)
        var_cb = sc.get("dp_vcb", shape, np.float32)
        _guided_filter_pair(
            cr_s0, cr, None, 3, eps_iso,
            scratch=sc, out1=cr_c, var_out=var_cr, precomputed_mean_p1=mcr3,
        )
        _guided_filter_pair(
            cb_s0, cb, None, 3, eps_iso,
            scratch=sc, out1=cb_c, var_out=var_cb, precomputed_mean_p1=mcb3,
        )
        var_cr += var_cb
        c_var_wide = var_cb
        _box_mean_plane(var_cr, 6, scratch=sc, out=c_var_wide)
        tau_iso2 = np.float32((0.036 + 0.026 * sc_c) ** 2)
        cv2 = var_cr
        np.multiply(c_var_wide, c_var_wide, out=cv2)
        tau_sq = np.float32(tau_iso2 * tau_iso2)
        np.add(cv2, tau_sq, out=tmp)
        tmp += np.float32(1e-18)
        w_iso = cv2
        w_iso /= tmp

        chroma_blend = np.float32(min(1.0, sc_c * 1.45))
        cr_c -= cr1
        cr_c *= w_iso
        cr1 += cr_c
        cr1 -= cr
        cr1 *= chroma_blend
        cr += cr1

        cb_c -= cb1
        cb_c *= w_iso
        cb1 += cb_c
        cb1 -= cb
        cb1 *= chroma_blend
        cb += cb1

    if detail.luminance_nr > 0:
        sl = float(detail.luminance_nr / 100.0)
        s_eff = sl ** 0.92
        # Mildly smoothed structural guide attenuates 1px uncorrelated shot noise variance by ~3.4x
        # while preserving thin 1-2px ink strokes, foliage, and edges.
        b3_y = sc.get("dp_yg", shape, np.float32)
        g1 = sc.get("dp_ygsq", shape, np.float32)
        _sep_conv_3(y, scratch=sc, out=b3_y)
        np.multiply(np.float32(0.35), y, out=g1)
        np.multiply(np.float32(0.65), b3_y, out=tmp)
        g1 += tmp
        # Photon shot noise in sRGB is stronger in dark shadows; highlights remain gentler.
        shadow_mult = b3_y
        np.clip(b3_y, np.float32(0.0), np.float32(1.0), out=tmp)
        np.subtract(np.float32(1.0), tmp, out=tmp)
        tmp *= tmp
        tmp *= np.float32(1.55)
        np.add(np.float32(0.65), tmp, out=shadow_mult)
        eps1 = sc.get("dp_cr1", shape, np.float32)
        y1 = sc.get("dp_cb1", shape, np.float32)
        var_g1 = sc.get("dp_vcr", shape, np.float32)
        y2 = sc.get("dp_cr2", shape, np.float32)
        var_y2 = sc.get("dp_vcb", shape, np.float32)
        np.multiply(np.float32((0.0040 + 0.025 * s_eff) ** 2), shadow_mult, out=eps1)
        _guided_filter_pair(g1, y, None, 2, eps1, scratch=sc, out1=y1, var_out=var_g1)

        # Stage 2 (r=4, 9x9) removes 4-8px flat shadow mottle; var_y2 measures denoised structure variance
        # weighted inversely by shadow_mult so mid/bright texture stays free of milky haze.
        np.multiply(np.float32((0.0025 + 0.014 * (s_eff ** 1.1)) ** 2), shadow_mult, out=eps1)
        _guided_filter_pair(y1, y1, None, 4, eps1, scratch=sc, out1=y2, var_out=var_y2)

        macro_keep = np.float32(0.25 + 0.72 * s_eff)
        np.multiply(np.float32(0.00008 + 0.00018 * s_eff), shadow_mult, out=tmp)
        np.add(var_y2, tmp, out=tmp)
        tmp += np.float32(1e-12)
        np.divide(var_y2, tmp, out=var_y2)
        var_y2 *= np.float32(0.90)
        np.subtract(np.float32(1.0), var_y2, out=var_y2)
        var_y2 *= macro_keep
        y2 -= y1
        var_y2 *= y2
        np.add(y1, var_y2, out=y2)  # y2 now holds y_mottle
        # Restore crisp micro-edge acutance using the noise-suppressed Stage-1 guide variance.
        np.multiply(np.float32(0.0014), shadow_mult, out=tmp)
        np.add(var_g1, tmp, out=tmp)
        tmp += np.float32(1e-12)
        np.divide(var_g1, tmp, out=var_g1)
        var_g1 *= np.float32(0.50)
        np.subtract(y, y1, out=tmp)
        var_g1 *= tmp
        y2 += var_g1  # y2 now holds y_nr
        luma_blend = np.float32(min(1.0, sl * 2.0))
        y2 -= y
        y2 *= luma_blend
        y += y2
        np.clip(y, np.float32(0.0), np.float32(1.0), out=y)

    if detail.sharpening > 0:
        amount = np.float32((detail.sharpening / 100.0) * 2.85)
        b3 = sc.get("dp_yg", shape, np.float32)
        b5 = sc.get("dp_ygsq", shape, np.float32)
        _sep_conv_3(y, scratch=sc, out=b3)
        _sep_conv_5(b3, scratch=sc, out=b5)
        high = sc.get("gf_mi", shape, np.float32)
        np.subtract(y, b3, out=high)
        high *= np.float32(0.62)
        np.subtract(b3, b5, out=tmp)
        tmp *= np.float32(0.38)
        high += tmp
        core_t = 0.0030 + 0.0045 * float(detail.luminance_nr / 100.0)
        core_sq = np.float32(core_t * core_t)
        high_sq = b5
        np.multiply(high, high, out=high_sq)
        np.add(high_sq, core_sq, out=tmp)
        tmp += np.float32(1e-12)
        np.multiply(high, high_sq, out=high)
        high /= tmp

        if detail.masking > 0:
            gx = b5
            if ww >= 2:
                np.subtract(b3[:, 2:], b3[:, :-2], out=gx[:, 1:-1])
                np.subtract(b3[:, 1], b3[:, 0], out=gx[:, 0])
                np.subtract(b3[:, -1], b3[:, -2], out=gx[:, -1])
            else:
                gx.fill(np.float32(0.0))
            gx *= np.float32(0.5)
            gx *= gx
            if hh >= 2:
                np.subtract(b3[2:, :], b3[:-2, :], out=tmp[1:-1, :])
                np.subtract(b3[1, :], b3[0, :], out=tmp[0, :])
                np.subtract(b3[-1, :], b3[-2, :], out=tmp[-1, :])
            else:
                tmp.fill(np.float32(0.0))
            tmp *= np.float32(0.5)
            tmp *= tmp
            gx += tmp
            np.sqrt(gx, out=gx)
            grad_mag = tmp
            _sep_conv_3(gx, scratch=sc, out=grad_mag)
            m = float(detail.masking / 100.0)
            tau_m = np.float32(0.0020 + 0.017 * (m ** 1.35))
            g2 = gx
            np.multiply(grad_mag, grad_mag, out=g2)
            t2 = np.float32(float(tau_m) ** 2 + 1e-12)
            np.add(g2, t2, out=tmp)
            np.divide(g2, tmp, out=g2)
            edge_mask = g2
        else:
            edge_mask = None

        lim = b3
        pos_mask = sc.get("dp_pos", shape, np.bool_)
        lim.fill(np.float32(0.18))
        np.greater_equal(high, np.float32(0.0), out=pos_mask)
        np.copyto(lim, np.float32(0.14), where=pos_mask)
        np.abs(high, out=tmp)
        tmp /= lim
        tmp += np.float32(1.0)
        high /= tmp  # halo_limited

        end_guard = lim
        np.multiply(np.float32(4.2), y, out=end_guard)
        np.subtract(np.float32(1.0), y, out=tmp)
        end_guard *= tmp
        end_guard += np.float32(0.25)
        np.clip(end_guard, np.float32(0.25), np.float32(1.0), out=end_guard)

        if edge_mask is not None:
            np.multiply(amount, edge_mask, out=tmp)
            tmp *= high
            tmp *= end_guard
            y += tmp
        else:
            np.multiply(amount, high, out=tmp)
            tmp *= end_guard
            y += tmp
        np.clip(y, np.float32(0.0), np.float32(1.0), out=y)

    dst = np.empty_like(srgb, dtype=np.float32) if out is None else out
    np.add(y, cr, out=dst[..., 0])
    np.clip(dst[..., 0], np.float32(0.0), np.float32(1.0), out=dst[..., 0])
    np.add(y, cb, out=dst[..., 2])
    np.clip(dst[..., 2], np.float32(0.0), np.float32(1.0), out=dst[..., 2])
    b_term = sc.get("dp_yg", shape, np.float32)
    np.multiply(np.float32(0.2126), cr, out=tmp)
    np.multiply(np.float32(0.0722), cb, out=b_term)
    tmp += b_term
    tmp /= np.float32(0.7152)
    np.subtract(y, tmp, out=dst[..., 1])
    np.clip(dst[..., 1], np.float32(0.0), np.float32(1.0), out=dst[..., 1])
    return dst


_DEFAULT_DETAIL_PATCH = _detail_patch


def apply_detail(
    srgb: np.ndarray,
    detail: DetailControls,
    *,
    cancel=None,
    scratch: Scratch | None = None,
) -> np.ndarray:
    """Process an encoded sRGB buffer in bounded 256-row halo strips; neutral is a no-op."""
    if not detail.active or srgb.size == 0:
        return srgb
    sc = Scratch() if scratch is None else scratch
    h, w = srgb.shape[:2]
    use_default = _detail_patch is _DEFAULT_DETAIL_PATCH

    def _run_patch_into(patch_src: np.ndarray, dst_slice: np.ndarray, out_top: int, out_rows: int) -> None:
        if use_default:
            if dst_slice is patch_src and out_top == 0 and out_rows == patch_src.shape[0]:
                _detail_patch(patch_src, detail, scratch=sc, out=dst_slice)
            else:
                patch_out = sc.get("det_out", patch_src.shape, np.float32)
                filtered = _detail_patch(patch_src, detail, scratch=sc, out=patch_out)
                dst_slice[:] = filtered[out_top : out_top + out_rows]
        else:
            filtered = _detail_patch(patch_src, detail, scratch=sc)
            dst_slice[:] = filtered[out_top : out_top + out_rows]

    # A single 256-row strip padded on both sides by DETAIL_HALO_PX (20px) is at most 296 rows.
    if h <= 256 + 2 * DETAIL_HALO_PX:
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        _run_patch_into(srgb, srgb, 0, h)
        return srgb
    prev_tail: np.ndarray | None = None
    for top in range(0, h, 256):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        bottom = min(h, top + 256)
        pad_top = max(0, top - DETAIL_HALO_PX)
        pad_bottom = min(h, bottom + DETAIL_HALO_PX)
        next_tail = srgb[bottom - DETAIL_HALO_PX : bottom].copy() if bottom < h else None
        if prev_tail is None:
            patch_in = srgb[pad_top:pad_bottom]
        else:
            lead = top - pad_top
            patch_in = sc.get("det_in", (pad_bottom - pad_top, w, 3), np.float32)
            patch_in[:lead] = prev_tail[-lead:]
            patch_in[lead:] = srgb[top:pad_bottom]
        _run_patch_into(patch_in, srgb[top:bottom], top - pad_top, bottom - top)
        prev_tail = next_tail
    return srgb
