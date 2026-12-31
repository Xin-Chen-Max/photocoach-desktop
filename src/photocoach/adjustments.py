"""Phase 1 shared float pipeline, used by preview and full export."""
from concurrent.futures import CancelledError
from functools import lru_cache

import numpy as np

from .imaging import render_srgb
from .lens import apply_chromatic_aberration, apply_vignetting
from .detail import DETAIL_HALO_PX, apply_detail
from .state import EditValues, IDENTITY_CURVE, validate_curve
from .composition import output_size, sample_composition, Composition
from .color_mixer import apply_color_mixer
from .color_grading import apply_color_grading
from .render_timing import timed
from .scratch import (
    Scratch,
    ScratchPool,
    in_strip_worker,
    resolve_strip_workers,
    run_strip_tasks,
)
from .gradients import (MASK_EDGE_HALO_PX, RenderGeometry, _DEFAULT_SOURCE_GRID,
                        local_mask_fields, perceptual_luma_guide)
from .spots import apply_spots, prepare_spots


_DEFAULT_SAMPLE_COMPOSITION = sample_composition
_POST_SRGB_BLOCK_PX = 65_536
_POW4_CHUNK_FLOATS = 32_768
_CURVE_CHUNK_FLOATS = 65_536
_CURVE_MAX_RELU_SLOPE_SUM = 200.0
_CURVE_MIN_RELU_Y = 1e-5


@lru_cache(maxsize=64)
def _prepare_rgb_curve(
    curve: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray, float, float, tuple[tuple[float, float], ...], float, float, bool, bool]:
    validated = validate_curve(curve)
    is_identity = validated == IDENTITY_CURVE
    cx = np.asarray([point[0] for point in validated], dtype=np.float32)
    cy = np.asarray([point[1] for point in validated], dtype=np.float32)
    cx.setflags(write=False)
    cy.setflags(write=False)
    cx64 = cx.astype(np.float64)
    cy64 = cy.astype(np.float64)
    y_min = float(cy64.min())
    y_max = float(cy64.max())
    dx64 = np.diff(cx64)
    if np.any(dx64 <= 0.0):
        return cx, cy, 0.0, 0.0, (), y_min, y_max, True, is_identity
    slopes64 = np.diff(cy64) / dx64
    dm64 = np.diff(slopes64)
    y0 = float(cy64[0])
    m0 = float(slopes64[0])
    knots = tuple(
        (float(xk), float(dmk))
        for xk, dmk in zip(cx64[1:-1], dm64)
        if dmk != 0.0
    )
    use_interp = bool(
        not np.all(np.isfinite(slopes64))
        or (abs(m0) + sum(abs(dmk) for _, dmk in knots)) > _CURVE_MAX_RELU_SLOPE_SUM
        or any(y_val <= _CURVE_MIN_RELU_Y for y_val in cy64[1:])
    )
    return cx, cy, y0, m0, knots, y_min, y_max, use_interp, is_identity


def _apply_rgb_curve_1d(
    flat: np.ndarray,
    prepared: tuple[np.ndarray, np.ndarray, float, float, tuple[tuple[float, float], ...], float, float, bool, bool],
    scratch: Scratch,
    *,
    clamped: bool,
) -> None:
    cx, cy, y0, m0, knots, y_min, y_max, use_interp, _ = prepared
    total = flat.size
    if total == 0:
        return
    if use_interp:
        for i in range(0, total, _CURVE_CHUNK_FLOATS):
            chunk = flat[i : i + _CURVE_CHUNK_FLOATS]
            chunk[:] = np.interp(chunk, cx, cy)
        return
    chunk_cap = min(total, _CURVE_CHUNK_FLOATS)
    v64_full = scratch.get("crv_v64", (chunk_cap,), np.float64)
    if not knots:
        for i in range(0, total, _CURVE_CHUNK_FLOATS):
            chunk = flat[i : i + _CURVE_CHUNK_FLOATS]
            n = chunk.size
            vv = v64_full[:n]
            np.copyto(vv, chunk)
            if not clamped:
                np.clip(vv, 0.0, 1.0, out=vv)
            vv *= m0
            vv += y0
            np.clip(vv, y_min, y_max, out=vv)
            np.copyto(chunk, vv, casting="unsafe")
        return
    acc_full = scratch.get("crv_a64", (chunk_cap,), np.float64)
    tmp_full = scratch.get("crv_t64", (chunk_cap,), np.float64)
    for i in range(0, total, _CURVE_CHUNK_FLOATS):
        chunk = flat[i : i + _CURVE_CHUNK_FLOATS]
        n = chunk.size
        vv = v64_full[:n]
        acc = acc_full[:n]
        tmp = tmp_full[:n]
        np.copyto(vv, chunk)
        if not clamped:
            np.clip(vv, 0.0, 1.0, out=vv)
        np.multiply(vv, m0, out=acc)
        acc += y0
        for xk, dmk in knots:
            np.subtract(vv, xk, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            tmp *= dmk
            acc += tmp
        np.clip(acc, y_min, y_max, out=acc)
        np.copyto(chunk, acc, casting="unsafe")


def _apply_strided_1d(slice_view: np.ndarray, scratch: Scratch, key: str, chunk_cap: int, fn) -> None:
    if slice_view.flags.c_contiguous:
        fn(slice_view.reshape(-1))
        return
    if slice_view.ndim >= 1 and slice_view.shape[0] > 1 and slice_view.size > chunk_cap:
        step = max(1, chunk_cap // max(1, slice_view.size // slice_view.shape[0]))
        for c0 in range(0, slice_view.shape[0], step):
            _apply_strided_1d(slice_view[c0 : c0 + step], scratch, key, chunk_cap, fn)
        return
    buf = scratch.get(key, slice_view.shape, np.float32)
    np.copyto(buf, slice_view)
    fn(buf.reshape(-1))
    np.copyto(slice_view, buf)


def apply_rgb_curve(
    block: np.ndarray,
    curve: tuple[tuple[float, float], ...],
    *,
    scratch: Scratch | None = None,
    clamped: bool = False,
) -> None:
    """Apply a validated piecewise-linear RGB tone curve in place on a float32 array."""
    if not isinstance(block, np.ndarray) or block.dtype != np.float32 or not block.flags.writeable:
        raise ValueError("RGB curve requires a writeable float32 array.")
    if curve is IDENTITY_CURVE:
        return
    try:
        prepared = _prepare_rgb_curve(curve)
    except TypeError:
        prepared = _prepare_rgb_curve(validate_curve(curve))
    if prepared[-1] or block.size == 0:
        return
    if scratch is None:
        scratch = Scratch()
    if block.flags.c_contiguous:
        _apply_rgb_curve_1d(block.reshape(-1), prepared, scratch, clamped=clamped)
        return
    if block.ndim == 0:
        _apply_rgb_curve_1d(block.reshape(1), prepared, scratch, clamped=clamped)
        return
    if block.ndim == 1:
        for i in range(0, block.shape[0], _CURVE_CHUNK_FLOATS):
            _apply_strided_1d(
                block[i : i + _CURVE_CHUNK_FLOATS],
                scratch,
                "crv_row",
                _CURVE_CHUNK_FLOATS,
                lambda flat: _apply_rgb_curve_1d(flat, prepared, scratch, clamped=clamped),
            )
        return
    for row in range(block.shape[0]):
        _apply_strided_1d(
            block[row],
            scratch,
            "crv_row",
            _CURVE_CHUNK_FLOATS,
            lambda flat: _apply_rgb_curve_1d(flat, prepared, scratch, clamped=clamped),
        )


def required_halo(values: EditValues) -> int:
    """Minimum spatial pixel halo needed for 0-LSB strip/ROI invariance."""
    mask_halo = MASK_EDGE_HALO_PX if any(g.active and g.edge_aware for g in values.local_gradients) else 0
    detail_halo = DETAIL_HALO_PX if values.detail.active else 0
    return detail_halo + mask_halo


def render_photo(linear, values, *, source_size=None, max_edge=None, cancel=None, timer=None,
                 scratch: Scratch | None = None, workers: int | None = None):
    """Shared composition then tonal pipeline; use bounded strips for full exports."""
    resolved_workers = resolve_strip_workers(workers)
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    if scratch is None:
        scratch = Scratch()
    source_size = source_size or (linear.shape[1], linear.shape[0])
    size = output_size(source_size, values.composition)
    if max_edge is not None:
        # Do not disguise a small cropped preview as native detail by upscaling
        # reduced source data. Its real pixel density drives detail requests.
        factor = min(1., max_edge/max(size), linear.shape[1]/source_size[0],
                     linear.shape[0]/source_size[1])
        target = (max(1, round(size[0]*factor)), max(1, round(size[1]*factor)))
        with timed(timer, "geometry"):
            geo_kw = {"workers": resolved_workers, "cancel": cancel} if sample_composition is _DEFAULT_SAMPLE_COMPOSITION else {}
            sampled = sample_composition(linear, values.composition, source_size=source_size,
                                         target_size=target, scratch=scratch, distortion=values.lens_corrections.distortion,
                                         **geo_kw)
        edit_kw = {"workers": resolved_workers} if render_edit is _DEFAULT_RENDER_EDIT else {}
        return render_edit(sampled, values, cancel=cancel, timer=timer, scratch=scratch,
                           geometry=RenderGeometry.full(source_size,values.composition,target,values.lens_corrections.distortion),
                           source_linear=linear, **edit_kw)
    is_identity_comp = values.composition == Composition() and not values.lens_corrections.distortion
    if is_identity_comp and (
        tuple(source_size) != (linear.shape[1], linear.shape[0])
        or size[0] * size[1] < 500_000
    ):
        edit_kw = {"workers": resolved_workers} if render_edit is _DEFAULT_RENDER_EDIT else {}
        return render_edit(linear, values, cancel=cancel, timer=timer, scratch=scratch,
                           geometry=RenderGeometry.full(source_size,values.composition,(linear.shape[1],linear.shape[0])),
                           source_linear=linear, **edit_kw)
    if not isinstance(values, EditValues):
        raise ValueError("Rendering requires validated editing values.")
    result = np.empty((size[1], size[0], 3), np.float32)
    halo = required_halo(values)
    strip_rows = 256 if halo else 128
    offsets = list(range(0, size[1], strip_rows))
    parallel = (
        1
        if (size[0] * size[1] < 500_000 or len(offsets) <= 1 or in_strip_worker())
        else resolved_workers
    )
    use_default_geo = sample_composition is _DEFAULT_SAMPLE_COMPOSITION
    use_default_edit = render_edit is _DEFAULT_RENDER_EDIT
    need_geo_out = bool(
        not is_identity_comp
        and (
            values.composition.angle
            or values.lens_corrections.distortion
            or tuple(source_size) != (linear.shape[1], linear.shape[0])
        )
    )

    def run_strip(top: int, sc: Scratch) -> None:
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        bottom = min(top + strip_rows, size[1])
        p_top = max(0, top - halo)
        p_bottom = min(size[1], bottom + halo)
        ph = p_bottom - p_top
        if is_identity_comp:
            sampled = linear[p_top:p_bottom]
        else:
            with timed(timer, "geometry"):
                geo_out = sc.get("rp_geo", (ph, size[0], 3), np.float32) if (need_geo_out and use_default_geo) else None
                geo_kw = {"out": geo_out, "workers": parallel, "cancel": cancel} if use_default_geo else {}
                sampled = sample_composition(
                    linear, values.composition,
                    source_size=source_size, rect=(0, p_top, size[0], p_bottom),
                    scratch=sc, distortion=values.lens_corrections.distortion,
                    **geo_kw,
                )
        geo = RenderGeometry(
            tuple(source_size), values.composition,
            (0, p_top, size[0], p_bottom), (size[0], ph),
            values.lens_corrections.distortion,
        )
        if use_default_edit:
            render_edit(
                sampled, values, cancel=cancel, timer=timer, scratch=sc,
                geometry=geo, source_linear=linear,
                valid_rect=(0, top - p_top, size[0], top - p_top + (bottom - top)) if halo else None,
                out=result[top:bottom],
            )
        else:
            padded = render_edit(
                sampled, values, cancel=cancel, timer=timer, scratch=sc,
                geometry=geo, source_linear=linear,
            )
            result[top:bottom] = (
                padded[top - p_top : top - p_top + (bottom - top)] if halo else padded
            )

    if parallel == 1:
        for top in offsets:
            run_strip(top, scratch)
    else:
        pool = ScratchPool()
        run_strip_tasks(
            offsets,
            lambda top: run_strip(top, pool.for_thread()),
            workers=parallel,
            cancel=cancel,
        )
    return result


def _apply_post_srgb(
    block: np.ndarray,
    values: EditValues,
    *,
    scratch: Scratch,
    timer=None,
) -> None:
    """Run encoded-sRGB tonal shaping, color grading, HSL, and RGB curve on one block."""
    with timed(timer, "tones"):
        _tone_block(block, values, scratch=scratch)
    if not values.color_grading.is_identity:
        with timed(timer, "color_grading"):
            apply_color_grading(block, values.color_grading, scratch=scratch, in_place=True)
    with timed(timer, "hsl"):
        apply_color_mixer(block, values.color_mixer, scratch=scratch)
    if values.rgb_curve != IDENTITY_CURVE:
        with timed(timer, "curve"):
            apply_rgb_curve(block, values.rgb_curve, scratch=scratch, clamped=True)


def render_edit(linear_rgb: np.ndarray, values: EditValues, *, cancel=None, timer=None,
                scratch: Scratch | None = None, geometry: RenderGeometry | None = None,
                source_linear: np.ndarray | None = None,
                valid_rect: tuple[int, int, int, int] | None = None,
                out: np.ndarray | None = None,
                workers: int | None = None) -> np.ndarray:
    """Lateral CA -> Spot removal -> Vignetting -> Exposure -> linear Highlights/Shadows -> base rendering -> SDR clip/OETF -> Whites/Blacks -> contrast -> saturation -> Vibrance -> Color Grading -> HSL -> RGB curve -> Detail.

    Contrast pivots encoded sRGB at 0.5 with slope 2**contrast. Saturation
    interpolates encoded RGB around weighted gray (0.2126,0.7152,0.0722).
    This gray is a display-space luma proxy, not physical luminance.
    Clip after contrast and saturation, then apply a piecewise-linear curve.
    """
    if not isinstance(values, EditValues):
        raise ValueError("Rendering requires validated editing values.")
    if scratch is None:
        scratch = Scratch()
    full_h, full_w = linear_rgb.shape[:2]
    if valid_rect is not None:
        if (
            not isinstance(valid_rect, (tuple, list))
            or len(valid_rect) != 4
            or any(isinstance(v, bool) or not isinstance(v, int) for v in valid_rect)
        ):
            raise ValueError("Invalid render valid_rect.")
        vx0, vy0, vx1, vy1 = valid_rect
        if not (0 <= vx0 < vx1 <= full_w and 0 <= vy0 < vy1 <= full_h):
            raise ValueError("valid_rect is outside linear_rgb.")
        out_w, out_h = vx1 - vx0, vy1 - vy0
    else:
        vx0, vy0, vx1, vy1 = 0, 0, full_w, full_h
        out_w, out_h = full_w, full_h
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != (out_h, out_w, 3)
        or out.dtype != np.float32
        or not out.flags.writeable
        or np.shares_memory(out, linear_rgb)
        or (source_linear is not None and np.shares_memory(out, source_linear))
    ):
        raise ValueError("Invalid render output buffer.")

    active_masks = any(g.active for g in values.local_gradients)
    active_spots = any(s.active for s in values.spots)
    active_ca = values.lens_corrections.has_ca
    vig_ev = values.lens_corrections.vignetting_ev
    has_spatial = active_ca or active_spots or active_masks or bool(vig_ev)
    if has_spatial:
        if geometry is None or geometry.target_size != (full_w, full_h):
            raise ValueError("Spatial adjustments require an explicit matching source sampling geometry.")
        if active_ca or active_spots:
            if source_linear is not None:
                src_lin = source_linear
            elif (values.composition == Composition() and not values.lens_corrections.distortion
                  and geometry.rect == (0, 0, *geometry.source_size)
                  and geometry.target_size == (full_w, full_h)):
                src_lin = linear_rgb
            else:
                raise ValueError("Active chromatic aberration or spot removals on cropped or transformed regions require source_linear.")
            prepared_spots = (
                prepare_spots(
                    values.spots, src_lin, geometry.source_size,
                    ca_red=values.lens_corrections.ca_red,
                    ca_blue=values.lens_corrections.ca_blue,
                )
                if active_spots else ()
            )
        else:
            src_lin = None
            prepared_spots = ()

    det_pad = DETAIL_HALO_PX if (valid_rect is not None and values.detail.active) else 0
    tx0 = max(0, vx0 - det_pad)
    ty0 = max(0, vy0 - det_pad)
    tx1 = min(full_w, vx1 + det_pad)
    ty1 = min(full_h, vy1 + det_pad)
    tw, th = tx1 - tx0, ty1 - ty0
    same_box = (tx0, ty0, tx1, ty1) == (vx0, vy0, vx1, vy1)
    work_from_scratch = bool(valid_rect is not None and not same_box and out is None)
    if same_box and out is not None:
        work = out
    elif valid_rect is not None and not same_box:
        work = scratch.get("re_work", (th, tw, 3), np.float32)
    else:
        work = np.empty((th, tw, 3), np.float32)

    sub_h = max(1, _POST_SRGB_BLOCK_PX // max(1, tw))

    with scratch.stage():
        if has_spatial:
            needs_edge_halo = active_masks and any(g.active and g.edge_aware for g in values.local_gradients)
            needs_guide = active_masks and any(g.active and g.uses_image_guide for g in values.local_gradients)
            if needs_edge_halo:
                if th <= 328:
                    strip_rows = th
                elif tw <= 2048:
                    strip_rows = 512
                else:
                    strip_rows = 256
            else:
                strip_rows = 64 if tw > 2048 else 128
            default_grid = RenderGeometry.source_grid is _DEFAULT_SOURCE_GRID
            for top in range(0, th, strip_rows):
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                bottom = min(top + strip_rows, th)
                if needs_edge_halo:
                    p_left = max(0, tx0 - MASK_EDGE_HALO_PX)
                    p_right = min(full_w, tx1 + MASK_EDGE_HALO_PX)
                    p_top = max(0, ty0 + top - MASK_EDGE_HALO_PX)
                    p_bottom = min(full_h, ty0 + bottom + MASK_EDGE_HALO_PX)
                    p_h, p_w = p_bottom - p_top, p_right - p_left
                    with timed(timer, "tones"):
                        p_rows = geometry.rows(p_top, p_bottom) if (p_left == 0 and p_right == full_w) else geometry.subrect(p_left, p_top, p_right, p_bottom)
                        if default_grid:
                            g_shape = (p_h, p_w)
                            p_grid = p_rows.source_grid(
                                scratch=scratch,
                                out=(scratch.get("re_gx", g_shape, np.float64), scratch.get("re_gy", g_shape, np.float64)),
                            )
                        else:
                            p_grid = p_rows.source_grid(scratch=scratch)
                        src_slice = linear_rgb[p_top:p_bottom, p_left:p_right]
                        ca_out = scratch.get("re_ca", src_slice.shape, np.float32) if active_ca else None
                        p_strip = apply_chromatic_aberration(
                            src_slice, p_rows,
                            values.lens_corrections.ca_red, values.lens_corrections.ca_blue,
                            source_linear=src_lin, grid=p_grid, scratch=scratch, out=ca_out,
                        )
                        if active_spots:
                            with timed(timer, "spots"):
                                p_strip = apply_spots(p_strip, values.spots, p_rows, src_lin, grid=p_grid, prepared=prepared_spots, cancel=cancel)
                        vig_out = (
                            (p_strip if (p_strip is not src_slice and p_strip.flags.writeable) else scratch.get("re_vig", p_strip.shape, np.float32))
                            if vig_ev else None
                        )
                        p_sampled = apply_vignetting(p_strip, p_rows, vig_ev, grid=p_grid, scratch=scratch, out=vig_out)
                        guide_l = perceptual_luma_guide(
                            p_sampled, values.exposure_ev, scratch=scratch,
                            out=scratch.get("re_gl", (p_h, p_w), np.float32),
                        )
                        p_fields, p_w_field = local_mask_fields(
                            values.local_gradients, p_rows, values.highlights, values.shadows,
                            grid=p_grid, guide_l=guide_l, scratch=scratch, reuse_outputs=True,
                        )
                        sy = slice((ty0 + top) - p_top, (ty0 + top) - p_top + (bottom - top))
                        sx = slice(tx0 - p_left, tx0 - p_left + tw)
                        sampled = p_sampled[sy, sx]
                        fields = tuple(f[sy, sx] for f in p_fields)
                        w_field = p_w_field[sy, sx] if p_w_field is not None else None
                else:
                    with timed(timer, "tones"):
                        rows = geometry.rows(ty0 + top, ty0 + bottom) if (tx0 == 0 and tx1 == full_w) else geometry.subrect(tx0, ty0 + top, tx1, ty0 + bottom)
                        if default_grid:
                            g_shape = (bottom - top, tw)
                            grid = rows.source_grid(
                                scratch=scratch,
                                out=(scratch.get("re_gx", g_shape, np.float64), scratch.get("re_gy", g_shape, np.float64)),
                            )
                        else:
                            grid = rows.source_grid(scratch=scratch)
                        src_slice = linear_rgb[ty0 + top : ty0 + bottom, tx0:tx1]
                        ca_out = scratch.get("re_ca", src_slice.shape, np.float32) if active_ca else None
                        strip_in = apply_chromatic_aberration(
                            src_slice, rows,
                            values.lens_corrections.ca_red, values.lens_corrections.ca_blue,
                            source_linear=src_lin, grid=grid, scratch=scratch, out=ca_out,
                        )
                        if active_spots:
                            with timed(timer, "spots"):
                                strip_in = apply_spots(strip_in, values.spots, rows, src_lin, grid=grid, prepared=prepared_spots, cancel=cancel)
                        vig_out = (
                            (strip_in if (strip_in is not src_slice and strip_in.flags.writeable) else scratch.get("re_vig", strip_in.shape, np.float32))
                            if vig_ev else None
                        )
                        sampled = apply_vignetting(strip_in, rows, vig_ev, grid=grid, scratch=scratch, out=vig_out)
                        if active_masks:
                            guide_l = (
                                perceptual_luma_guide(
                                    sampled, values.exposure_ev, scratch=scratch,
                                    out=scratch.get("re_gl", (bottom - top, tw), np.float32),
                                )
                                if needs_guide else None
                            )
                            fields, w_field = local_mask_fields(
                                values.local_gradients, rows, values.highlights, values.shadows,
                                grid=grid, guide_l=guide_l, scratch=scratch, reuse_outputs=True,
                            )
                        else:
                            fields = None
                            w_field = None
                n_strip = bottom - top
                for r0 in range(0, n_strip, sub_h):
                    r1 = min(n_strip, r0 + sub_h)
                    blk_fields = tuple(f[r0:r1] for f in fields) if fields is not None else None
                    blk_warmth = w_field[r0:r1] if w_field is not None else None
                    blk_dst = work[top + r0 : top + r1]
                    with timed(timer, "tones"):
                        render_srgb(
                            sampled[r0:r1], values.exposure_ev,
                            highlights=values.highlights, shadows=values.shadows,
                            cancel=cancel, scratch=scratch, local_fields=blk_fields,
                            local_warmth=blk_warmth, base_rendering=values.base_rendering,
                            out=blk_dst,
                        )
                    _apply_post_srgb(blk_dst, values, scratch=scratch, timer=timer)
        else:
            for r0 in range(0, th, sub_h):
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                r1 = min(th, r0 + sub_h)
                blk_dst = work[r0:r1]
                with timed(timer, "tones"):
                    render_srgb(
                        linear_rgb[ty0 + r0 : ty0 + r1, tx0:tx1],
                        values.exposure_ev, highlights=values.highlights, shadows=values.shadows,
                        cancel=cancel, scratch=scratch, base_rendering=values.base_rendering,
                        out=blk_dst,
                    )
                _apply_post_srgb(blk_dst, values, scratch=scratch, timer=timer)

    if values.detail.active:
        with timed(timer, "detail"):
            apply_detail(work, values.detail, cancel=cancel, scratch=scratch, workers=workers)

    trimmed = work[vy0 - ty0 : vy1 - ty0, vx0 - tx0 : vx1 - tx0]
    if out is not None:
        if work is not out:
            np.copyto(out, trimmed)
        return out
    if work_from_scratch:
        return trimmed.copy()
    return trimmed


_DEFAULT_RENDER_EDIT = render_edit


def _apply_whites_blacks_1d(
    flat: np.ndarray,
    whites: float,
    blacks: float,
    scratch: Scratch,
) -> None:
    """Apply float64-squared endpoint shaping on a contiguous 1D float32 slice in L2 chunks."""
    cw = np.float32(0.25 * whites) if whites else None
    cb = np.float32(0.25 * blacks) if blacks else None
    zero = np.float32(0.0)
    one = np.float32(1.0)
    total = flat.size
    if total == 0:
        return
    chunk_cap = min(total, _POW4_CHUNK_FLOATS)
    buf64_full = scratch.get("tb_f64", (chunk_cap,), np.float64)
    shift_full = scratch.get("tb_s32", (chunk_cap,), np.float32)
    tmp_full = scratch.get("tb_t32", (chunk_cap,), np.float32) if (cw is not None and cb is not None) else None
    for i in range(0, total, _POW4_CHUNK_FLOATS):
        v = flat[i : i + _POW4_CHUNK_FLOATS]
        n = v.size
        b64 = buf64_full[:n]
        s32 = shift_full[:n]
        if cw is not None:
            np.copyto(b64, v)
            b64 *= b64
            b64 *= b64
            np.copyto(s32, b64, casting="unsafe")
            s32 *= cw
            if cb is not None:
                assert tmp_full is not None
                t32 = tmp_full[:n]
                np.subtract(one, v, out=t32)
                np.copyto(b64, t32)
                b64 *= b64
                b64 *= b64
                np.copyto(t32, b64, casting="unsafe")
                t32 *= cb
                s32 += t32
        elif cb is not None:
            np.subtract(one, v, out=s32)
            np.copyto(b64, s32)
            b64 *= b64
            b64 *= b64
            np.copyto(s32, b64, casting="unsafe")
            s32 *= cb
        v += s32
        np.clip(v, zero, one, out=v)


def _tone_block(block, values, *, scratch: Scratch | None = None):
    """Whites/Blacks -> contrast -> saturation -> Vibrance, in place on one row block."""
    if block.size == 0 or not (values.whites or values.blacks or values.contrast or values.saturation != 1 or values.vibrance):
        return
    if scratch is None:
        scratch = Scratch()
    rows_per_block = max(1, _POST_SRGB_BLOCK_PX // max(1, block.shape[1]))
    if block.shape[0] > rows_per_block:
        for top in range(0, block.shape[0], rows_per_block):
            _tone_block(block[top : top + rows_per_block], values, scratch=scratch)
        return
    if values.whites or values.blacks:
        # Smooth monotone shared-channel endpoint shaping in encoded sRGB.
        if block.flags.c_contiguous:
            _apply_whites_blacks_1d(block.reshape(-1), values.whites, values.blacks, scratch)
        else:
            for row in range(block.shape[0]):
                _apply_strided_1d(
                    block[row],
                    scratch,
                    "tb_row",
                    _POW4_CHUNK_FLOATS,
                    lambda flat: _apply_whites_blacks_1d(flat, values.whites, values.blacks, scratch),
                )
    if values.contrast:
        block -= np.float32(.5)
        block *= np.float32(2 ** values.contrast)
        block += np.float32(.5)
        np.clip(block, 0, 1, out=block)
    shape = block.shape[:2]
    if values.saturation != 1 or values.vibrance:
        red = scratch.get("hsl_r", shape, np.float32)
        green = scratch.get("hsl_g", shape, np.float32)
        blue = scratch.get("hsl_b", shape, np.float32)
        np.copyto(red, block[..., 0])
        np.copyto(green, block[..., 1])
        np.copyto(blue, block[..., 2])
        channels = (red, green, blue)
        gray2 = scratch.get("hsl_b0", shape, np.float32)
        tmp2 = scratch.get("hsl_b1", shape, np.float32)
        if values.saturation != 1:
            sat_factor = np.float32(values.saturation)
            np.multiply(red, np.float32(.2126), out=gray2)
            np.multiply(green, np.float32(.7152), out=tmp2)
            gray2 += tmp2
            np.multiply(blue, np.float32(.0722), out=tmp2)
            gray2 += tmp2
            for channel, plane in enumerate(channels):
                plane -= gray2
                plane *= sat_factor
                plane += gray2
                np.clip(plane, 0, 1, out=plane if values.vibrance else block[..., channel])
        if values.vibrance:
            maximum = scratch.get("hsl_max", shape, np.float32)
            minimum = scratch.get("hsl_min", shape, np.float32)
            sat = scratch.get("hsl_sat", shape, np.float32)
            pos = scratch.get("hsl_col", shape, np.bool_)
            inv_pos = scratch.get("hsl_mask", shape, np.bool_)
            np.maximum(red, green, out=maximum)
            np.maximum(maximum, blue, out=maximum)
            np.minimum(red, green, out=minimum)
            np.minimum(minimum, blue, out=minimum)
            np.subtract(maximum, minimum, out=tmp2)
            np.greater(maximum, np.float32(0.0), out=pos)
            np.maximum(maximum, np.float32(0.0), out=maximum)
            np.logical_not(pos, out=inv_pos)
            maximum += inv_pos
            np.divide(tmp2, maximum, out=sat)
            sat *= pos
            np.subtract(np.float32(1), sat, out=sat)
            np.square(sat, out=sat)
            sat *= np.float32(values.vibrance)
            sat += np.float32(1)
            np.multiply(red, np.float32(.2126), out=gray2)
            np.multiply(green, np.float32(.7152), out=tmp2)
            gray2 += tmp2
            np.multiply(blue, np.float32(.0722), out=tmp2)
            gray2 += tmp2
            for channel, plane in enumerate(channels):
                plane -= gray2
                plane *= sat
                plane += gray2
                np.clip(plane, 0, 1, out=block[..., channel])
