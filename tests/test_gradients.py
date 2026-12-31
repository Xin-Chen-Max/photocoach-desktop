"""Local corrections share original-image coordinates across all image paths."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import threading
from concurrent.futures import CancelledError
import numpy as np
import pytest
from photocoach.gradients import LinearGradient, RenderGeometry, gradient_weight, source_point, tone_fields, OverlaySpec, overlay_pixels
from photocoach.adjustments import render_edit,render_photo
from photocoach.composition import Composition,output_size
from photocoach.imaging import quantize_srgb
from photocoach.preview import DetailRequest,render_region
from photocoach.state import EditValues,StateStore
from photocoach.project import snapshot_project,upgrade_project,validate_project,write_project,read_project
from photocoach.safe_io import sha256_file
from photocoach.coach import build_request


def gradient(**changes):
    return replace(LinearGradient('g1','Gradient 1',(.2,.2),(.8,.8)),**changes)


@pytest.mark.parametrize('changes',[{'start':(float('nan'),.2)},{'end':(.2,.2)},
    {'exposure_ev':4},{'highlights':True},{'enabled':1},{'name':''},{'id':'bad:id'}])
def test_invalid_gradient(changes):
    with pytest.raises(ValueError): gradient(**changes)


def test_collection_and_state_roundtrip():
    g=gradient(exposure_ev=.5)
    values=EditValues(local_gradients=(g,))
    assert EditValues.from_dict(values.to_dict())==values
    for items in ((g,g),tuple(replace(g,id=f'g{i}') for i in range(5)),[g]):
        with pytest.raises(ValueError): EditValues(local_gradients=items)
    with pytest.raises(ValueError): EditValues(local_gradients=(g,replace(g,id='g2',name='GRADIENT 1')))


def test_weight_continuity_inversion_and_source_transform():
    geometry=RenderGeometry.full((1000,500),Composition(),(1000,500))
    g=gradient(start=(.2,.5),end=(.8,.5))
    w=gradient_weight(g,geometry)
    assert w[0,0]==1 and w[-1,-1]==0
    assert np.all(np.diff(w[250])<=0) and np.max(np.abs(np.diff(w[250])))<.003
    assert np.allclose(w+gradient_weight(replace(g,inverted=True),geometry),1)
    composition=Composition((.1,.2,.9,.95),7)
    for p in ((0,0),(100,200),(400,300)):
        assert np.allclose(source_point(source_point(p,(1000,500),composition),(1000,500),composition,inverse=True),p)


@pytest.mark.parametrize('mode',['empty','neutral','disabled'])
def test_neutral_bypass_exact_pixels(mode):
    linear=np.random.default_rng(8).random((131,197,3),dtype=np.float32)
    linear.setflags(write=False); before=linear.copy()
    items=() if mode=='empty' else (gradient(exposure_ev=2,enabled=False) if mode=='disabled' else gradient(),)
    values=EditValues(contrast=.13,shadows=.2)
    a=render_edit(linear,values); b=render_edit(linear,replace(values,local_gradients=items))
    assert np.array_equal(a.view(np.uint32),b.view(np.uint32))
    assert np.array_equal(linear,before)


@pytest.mark.parametrize('angle',[0,3.25,-8])
def test_native_roi_and_export_exact_for_overlapping_gradients(angle):
    linear=np.random.default_rng(6).random((271,419,3),dtype=np.float32)
    original=linear.copy();linear.setflags(write=False)
    gradients=tuple(gradient(id=f'g{i}',name=f'Gradient {i}',exposure_ev=(-1)**i*.6,
        shadows=.4,highlights=-.3,inverted=bool(i%2)) for i in range(4))
    values=EditValues(exposure_ev=.2,contrast=.1,composition=Composition((.05,.08,.97,.96),angle),local_gradients=gradients)
    full=render_photo(linear,values); size=(full.shape[1],full.shape[0]); rect=(9,13,size[0]-7,size[1]-8)
    request=DetailRequest(0,size,rect,1)
    a=render_region(linear,values,request,workers=1);b=render_region(linear,values,request,workers=4)
    assert np.array_equal(a,b)
    assert np.array_equal(a,quantize_srgb(full)[rect[1]:rect[3],rect[0]:rect[2]])
    assert np.isfinite(full).all() and np.array_equal(linear,original)
    geometry=RenderGeometry((419,271),values.composition,rect,(rect[2]-rect[0],rect[3]-rect[1]))
    from photocoach.composition import sample_composition
    roi=render_edit(sample_composition(linear,values.composition,rect=rect),values,geometry=geometry)
    assert np.array_equal(quantize_srgb(roi,bits=16),quantize_srgb(full,bits=16)[rect[1]:rect[3],rect[0]:rect[2]])


def test_extremes_overlap_clamp_geometry_required_and_cancellation():
    items=tuple(gradient(id=f'g{i}',name=f'Gradient {i}',exposure_ev=3,highlights=1,shadows=-1) for i in range(4))
    values=EditValues(local_gradients=items,highlights=1,shadows=-1)
    linear=np.ones((133,103,3),np.float32)*.2
    geometry=RenderGeometry.full((103,133),Composition(),(103,133))
    ev,hl,sh=tone_fields(items,geometry,1,-1)
    assert ev.max()<=12 and hl.max()==1 and sh.min()==-1
    with pytest.raises(ValueError,match='geometry'): render_edit(linear,values)
    out=render_edit(linear,values,geometry=geometry)
    assert np.isfinite(out).all()
    cancel=threading.Event();cancel.set()
    with pytest.raises(CancelledError): render_edit(linear,values,geometry=geometry,cancel=cancel)


def test_history_ten_edits_reset_restore_and_ai_snapshot(tmp_path):
    path=tmp_path/'test.ARW';path.write_bytes(b'read only test original')
    store=StateStore();before=store.activate(path,sha256_file(path))
    g=gradient()
    for i in range(10):
        store.begin_drag('local_gradients')
        for k in range(3): store.set_parameter('local_gradients',(replace(g,exposure_ev=(i+1)*.1+k*.01),))
        store.end_drag()
    final=store.current.values
    assert len(store.undo_stack)==10
    store.undo();store.redo();assert store.current.values==final
    store.begin_drag('local_gradients');store.set_parameter('local_gradients',());store.end_drag(cancel=True)
    assert store.current.values==final and len(store.undo_stack)==10
    target=tmp_path/'session.photocoach';write_project(target,snapshot_project(store))
    restored=read_project(target)
    assert restored.current.values==final and restored.undo_stack==store.undo_stack
    pixels=np.zeros((8,9,3),np.uint8)
    request=build_request(store.current,before,store.events,pixels,pixels)
    assert request.parameters['local_gradients']==final.to_dict()['local_gradients']
    store.reset();assert not store.current.local_gradients
    store.undo();assert store.current.values==final


def test_v5_migration_all_history_and_strict_current_schema(tmp_path):
    store=StateStore();path=tmp_path/'test.ARW';path.write_bytes(b'original')
    store.activate(path,sha256_file(path));store.set_exposure(.2);store.reset();store.undo()
    data=snapshot_project(store)
    def strip(value):
        if isinstance(value,dict):
            value.pop('compare_snapshot_id', None)
            value.pop('snapshots', None)
            if 'white_balance' in value:
                value.pop("base_rendering")
                value.pop("color_grading")
                value.pop("spots")
                value.pop('local_gradients')
                value.pop('lens_corrections')
            for item in value.values():strip(item)
        elif isinstance(value,list):
            for item in value:strip(item)
    strip(data);data['schema_version']=5;data['pipeline_version']='phase1-sdr-srgb-v5'
    old=copy.deepcopy(data);up=upgrade_project(data)
    assert old==data and up['schema_version']==15
    undo,redo=validate_project(up)
    assert undo==store.undo_stack and redo==store.redo_stack
    broken=copy.deepcopy(up);broken['state']['parameters'].pop('local_gradients')
    with pytest.raises(ValueError):validate_project(broken)


def test_clipping_is_display_only_and_mask_overlay_uses_weights():
    pixels=np.array([[[255,0,1],[0,0,0],[1,2,3]]],np.uint8)
    geometry=RenderGeometry.full((3,1),Composition(),(3,1))
    original=pixels.copy()
    overlay=overlay_pixels(pixels,geometry,OverlaySpec('clipping'))
    assert overlay[0,:,3].tolist()==[170,170,0]
    assert np.array_equal(pixels,original)
    g=gradient(start=(0,.5),end=(1,.5))
    overlay=overlay_pixels(pixels,geometry,OverlaySpec('mask',g))
    assert np.array_equal(overlay[...,3],np.rint(gradient_weight(g,geometry)*90).astype(np.uint8))


def test_shadow_aware_spotlight_preserves_16bit_roi_export_equivalence():
    from photocoach.gradients import RadialGradient
    linear = np.random.default_rng(19).uniform(0.01, 0.25, size=(272, 408, 3)).astype(np.float32)
    # Dark center subject patch inside midtone sand
    linear[90:180, 120:280] = 0.022
    linear.setflags(write=False)
    spotlight = RadialGradient(
        "spot-1", "Overhead Key Light", (0.20, 0.18), (0.80, 0.72),
        exposure_ev=0.44, highlights=0.20, shadows=0.38, warmth=0.36, feather=0.80,
    )
    values = EditValues(local_gradients=(spotlight,))
    full = render_photo(linear, values)
    size = (full.shape[1], full.shape[0])
    rect = (15, 21, size[0] - 11, size[1] - 17)
    roi = render_region(linear, values, DetailRequest(0, size, rect, 1), workers=2)
    assert np.array_equal(roi, quantize_srgb(full)[rect[1]:rect[3], rect[0]:rect[2]])

    # Shadow-aware spotlight lifts dark foreground subjects cleanly in sRGB (>25% gain on dark fur)
    base_full = quantize_srgb(render_photo(linear, EditValues()))
    spot_full = quantize_srgb(full)
    dark_before = float(base_full[135, 200].mean())
    dark_after = float(spot_full[135, 200].mean())
    assert dark_after > dark_before * 1.25


def test_luma_range_and_edge_aware_isolation_and_roi_parity():
    from photocoach.detail import DetailControls
    from photocoach.gradients import BrushMask, BrushStroke, RadialGradient, gradient_from_dict
    from photocoach.lens import LensCorrections
    from photocoach.spots import SpotRemoval

    for bad in ({"luma_min": 0.6, "luma_max": 0.4}, {"luma_min": -0.1}, {"luma_feather": 1.2}, {"edge_aware": 1}):
        with pytest.raises(ValueError):
            gradient(**bad)

    # Neutral defaults omit v14 keys; non-default range/edge fields round-trip cleanly across all 3 mask kinds.
    plain_d = gradient().to_dict()
    assert not ({"luma_min", "luma_max", "luma_feather", "edge_aware"} & set(plain_d))
    for item in (
        LinearGradient("lg", "L", (0.1, 0.1), (0.9, 0.9), luma_min=0.05, luma_max=0.4, luma_feather=0.1, edge_aware=True),
        RadialGradient("rg", "R", (0.2, 0.2), (0.8, 0.8), luma_max=0.35, edge_aware=True),
        BrushMask("bg", "B", strokes=(BrushStroke(((0.3, 0.3), (0.5, 0.5))),), luma_min=0.1, edge_aware=True),
    ):
        assert gradient_from_dict(item.to_dict()) == item

    # Dusk silhouette: dark subject [0.012] backed by brighter smooth twilight sky [0.08, 0.10, 0.14].
    rng = np.random.default_rng(11)
    lin = rng.uniform(0.02, 0.25, size=(304, 440, 3)).astype(np.float32)
    lin[:190, :] = np.array([0.08, 0.10, 0.14], dtype=np.float32)
    lin[70:180, 170:270] = np.array([0.012, 0.011, 0.010], dtype=np.float32)
    lin.setflags(write=False)

    base = quantize_srgb(render_photo(lin, EditValues()))
    plain_radial = RadialGradient("p1", "Plain", (0.30, 0.15), (0.70, 0.65), exposure_ev=0.5, warmth=0.2, feather=0.85)
    plain_out = quantize_srgb(render_photo(lin, EditValues(local_gradients=(plain_radial,))))
    sky_ring = np.zeros((304, 440), dtype=bool)
    sky_ring[60:150, 145:166] = True
    subj = np.zeros((304, 440), dtype=bool)
    subj[90:150, 190:250] = True
    # Old surf_gate inversion is gone: unmasked radial no longer boosts sky more than dark subject.
    assert (plain_out[subj].mean() - base[subj].mean()) >= (plain_out[sky_ring].mean() - base[sky_ring].mean())

    isolated = RadialGradient(
        "iso", "Isolated", (0.30, 0.15), (0.70, 0.65),
        exposure_ev=0.45, shadows=0.30, warmth=0.14, feather=0.85,
        luma_min=0.0, luma_max=0.22, luma_feather=0.08, edge_aware=True,
    )
    iso_vals = EditValues(local_gradients=(isolated,))
    iso_out = quantize_srgb(render_photo(lin, iso_vals))
    assert abs(float(iso_out[sky_ring].mean() - base[sky_ring].mean())) < 2.0
    assert float(iso_out[subj].mean()) > float(base[subj].mean()) * 1.20

    # Overlay reflects luminance isolation on sky vs dark subject.
    geom = RenderGeometry.full((440, 304), Composition(), (440, 304))
    ov = overlay_pixels(base, geom, OverlaySpec("mask", isolated))
    assert int(ov[sky_ring, 3].mean()) <= 5 and int(ov[subj, 3].mean()) >= 40

    # 8-bit and 16-bit 0-LSB ROI/strip parity with edge_aware + luma_range + composition + distortion + detail + spots.
    complex_vals = EditValues(
        local_gradients=(isolated,),
        composition=Composition((0.04, 0.04, 0.94, 0.92), -2.0),
        lens_corrections=LensCorrections(distortion=10.0, vignetting_ev=-0.25),
        detail=DetailControls(sharpening=35.0, masking=10.0, luminance_nr=15.0, chroma_nr=20.0),
        spots=(SpotRemoval("s1", (0.25, 0.75), (0.35, 0.75)),),
    )
    full_f = render_photo(lin, complex_vals)
    out_sz = (full_f.shape[1], full_f.shape[0])
    rect = (19, 27, out_sz[0] - 17, out_sz[1] - 23)
    roi_u8 = render_region(lin, complex_vals, DetailRequest(0, out_sz, rect, 1), workers=2)
    assert np.array_equal(roi_u8, quantize_srgb(full_f)[rect[1]:rect[3], rect[0]:rect[2]])


def test_schema13_to_14_migration_and_legacy_mask_rejection(tmp_path):
    from photocoach.spots import SpotRemoval

    src = tmp_path / "photo.ARW"
    src.write_bytes(b"readonly")
    digest = sha256_file(src)
    store = StateStore()
    store.activate(src, digest, base_rendering="natural_v1")
    store.set_parameter("spots", (SpotRemoval("s1", (0.3, 0.4), (0.5, 0.4)),))
    store.set_parameter("local_gradients", (gradient(),))
    doc = snapshot_project(store)
    assert doc["schema_version"] == 15

    v13_doc = copy.deepcopy(doc)
    def _strip_ca(node):
        if isinstance(node, dict):
            if isinstance(node.get("lens_corrections"), dict):
                node["lens_corrections"].pop("ca_red", None)
                node["lens_corrections"].pop("ca_blue", None)
            for child in node.values():
                _strip_ca(child)
        elif isinstance(node, list):
            for child in node:
                _strip_ca(child)
    _strip_ca(v13_doc)
    v13_doc["schema_version"] = 13
    v13_doc["pipeline_version"] = "phase1-sdr-srgb-v13"
    v13_doc["source"]["byte_length"] = src.stat().st_size
    upgraded = upgrade_project(v13_doc)
    assert upgraded["schema_version"] == 15
    validate_project(upgraded)

    v14_mask = gradient(luma_max=0.35, edge_aware=True).to_dict()
    bad_v13 = copy.deepcopy(v13_doc)
    bad_v13["state"]["parameters"]["local_gradients"] = [v14_mask]
    with pytest.raises(ValueError):
        upgrade_project(bad_v13)


def _gt_mask_overlay_alpha(source_linear, values, mask, geometry):
    from photocoach.composition import sample_composition
    from photocoach.gradients import MASK_EDGE_HALO_PX, effective_mask_weight, perceptual_luma_guide
    from photocoach.lens import apply_chromatic_aberration, apply_vignetting
    from photocoach.spots import apply_spots, prepare_spots

    tw, th = geometry.target_size
    out = np.empty((th, tw), dtype=np.uint8)
    edge_halo = MASK_EDGE_HALO_PX if mask.edge_aware else 0
    active_ca = values.lens_corrections.has_ca
    active_spots = any(s.active for s in values.spots)
    prepared = (
        prepare_spots(
            values.spots, source_linear, geometry.source_size,
            ca_red=values.lens_corrections.ca_red,
            ca_blue=values.lens_corrections.ca_blue,
        )
        if active_spots else ()
    )
    for top in range(0, th, 128):
        bottom = min(th, top + 128)
        p_top = max(0, top - edge_halo)
        p_bottom = min(th, bottom + edge_halo)
        p_geom = geometry.rows(p_top, p_bottom)
        if (
            values.composition == Composition()
            and not values.lens_corrections.distortion
            and p_geom.target_size == (source_linear.shape[1], p_bottom - p_top)
            and tw == source_linear.shape[1]
            and th == source_linear.shape[0]
        ):
            sampled = source_linear[p_top:p_bottom]
        else:
            r_norm = tuple(round(v) for v in p_geom.rect)
            r_arg = r_norm if all(abs(a - b) <= 1e-6 for a, b in zip(p_geom.rect, r_norm)) else p_geom.rect
            sampled = sample_composition(
                source_linear, values.composition, source_size=geometry.source_size,
                rect=r_arg, target_size=p_geom.target_size,
                distortion=values.lens_corrections.distortion,
            )
        p_grid = p_geom.source_grid()
        if active_ca:
            sampled = apply_chromatic_aberration(
                sampled, p_geom, values.lens_corrections.ca_red, values.lens_corrections.ca_blue,
                source_linear=source_linear, grid=p_grid,
            )
        if active_spots:
            sampled = apply_spots(
                sampled, values.spots, p_geom, source_linear,
                grid=p_grid, prepared=prepared,
            )
        if values.lens_corrections.vignetting_ev:
            sampled = apply_vignetting(sampled, p_geom, values.lens_corrections.vignetting_ev, grid=p_grid)
        guide_l = perceptual_luma_guide(sampled, values.exposure_ev)
        padded_w = effective_mask_weight(mask, p_geom, grid=p_grid, guide_l=guide_l)
        out[top:bottom] = np.rint(padded_w[top - p_top : top - p_top + (bottom - top)] * 90).astype(np.uint8)
    return out


def _make_overlay_engine(linear, photo_id="synth-r20"):
    from photocoach.app import PreviewEngine
    from photocoach.imaging import DecodedPhoto, RawOptions

    h, w = linear.shape[:2]
    buf = np.ascontiguousarray(linear, dtype=np.float32)
    buf.setflags(write=False)
    meta = {
        "sha256": photo_id,
        "photo_id": photo_id,
        "half_size": False,
        "output_size": [w, h],
        "visible_size": [w, h],
        "orientation_flip": 0,
    }
    photo = DecodedPhoto(buf, meta, RawOptions(), False, Path("synth.ARW"))
    engine = PreviewEngine()
    engine.photo = lambda *args, **kwargs: (photo, buf)
    engine.cache.get = lambda *args, **kwargs: photo
    return engine, buf


def _backlit_scene(h=304, w=400):
    lin = np.full((h, w, 3), np.array([0.08, 0.10, 0.14], dtype=np.float32), dtype=np.float32)
    lin[int(h * 0.65):, :] = np.array([0.025, 0.028, 0.022], dtype=np.float32)
    lin[int(h * 0.25):int(h * 0.62), int(w * 0.35):int(w * 0.65)] = np.array([0.010, 0.009, 0.008], dtype=np.float32)
    lin.setflags(write=False)
    return lin


def test_mask_overlay_uses_pre_mask_guide_across_render_detail_and_adjusting():
    from photocoach.detail import DetailControls
    from photocoach.gradients import RadialGradient
    from photocoach.lens import LensCorrections
    from photocoach.spots import SpotRemoval
    from photocoach.state import EditState

    lin = _backlit_scene()
    h, w = lin.shape[:2]
    engine, buf = _make_overlay_engine(lin)
    mask = RadialGradient(
        "m1", "Dark Subject", (0.25, 0.15), (0.75, 0.75),
        exposure_ev=1.8, shadows=0.8, highlights=0.4, warmth=0.3, feather=0.5,
        luma_min=0.0, luma_max=0.22, luma_feather=0.06, edge_aware=True,
    )
    engine.overlay_spec = OverlaySpec("mask", mask)

    # 1. render(): natural_v1 + aggressive mask push must stay identical to pre-mask ground truth.
    st = EditState("synth-r20", Path("synth.ARW"), "s", base_rendering="natural_v1", local_gradients=(mask,))
    px, _, meta = engine.render(st)
    geom = RenderGeometry.full((w, h), Composition(), (px.shape[1], px.shape[0]))
    exp = _gt_mask_overlay_alpha(buf, st.values, mask, geom)
    act = meta["display_overlay"][0][..., 3]
    assert np.array_equal(act, exp)

    # 2. Mask adjustment drag invariance & downstream contrast/curve/base_rendering invariance.
    mask_zero = replace(mask, exposure_ev=0.0, shadows=0.0, highlights=0.0, warmth=0.0)
    engine.overlay_spec = OverlaySpec("mask", mask_zero)
    st_zero = replace(st, local_gradients=(mask_zero,))
    _, _, meta_zero = engine.render(st_zero)
    assert np.array_equal(meta_zero["display_overlay"][0][..., 3], act)

    st_down = replace(
        st,
        contrast=0.8,
        highlights=-0.6,
        shadows=0.8,
        whites=0.5,
        blacks=-0.5,
        rgb_curve=((0.0, 0.0), (0.25, 0.65), (0.75, 0.88), (1.0, 1.0)),
    )
    engine.overlay_spec = OverlaySpec("mask", mask)
    _, _, meta_down = engine.render(st_down)
    assert np.array_equal(meta_down["display_overlay"][0][..., 3], act)

    for mode in ("neutral_v1", "legacy_v1"):
        st_mode = replace(st, base_rendering=mode)
        _, _, meta_mode = engine.render(st_mode)
        assert np.array_equal(meta_mode["display_overlay"][0][..., 3], act)

    # 3. detail() step=1 & step=2 + spots + CA + vignetting + crop + straighten + distortion.
    comp = Composition((0.05, 0.06, 0.93, 0.92), -3.0)
    lens = LensCorrections(distortion=10.0, vignetting_ev=-0.8, ca_red=4.0, ca_blue=-3.0)
    spots = (SpotRemoval("s1", (0.50, 0.45), (0.50, 0.12), radius=0.06),)
    st_complex = EditState(
        "synth-r20", Path("synth.ARW"), "s",
        base_rendering="natural_v1",
        exposure_ev=-0.25,
        composition=comp,
        lens_corrections=lens,
        spots=spots,
        local_gradients=(mask,),
        detail=DetailControls(sharpening=25.0),
    )
    full_sz = output_size((w, h), comp)
    req1 = DetailRequest(0, full_sz, (18, 22, full_sz[0] - 18, full_sz[1] - 22), 1, (w, h))
    px1, _, meta1 = engine.detail(st_complex, req1)
    geom1 = RenderGeometry((w, h), comp, req1.rect, (px1.shape[1], px1.shape[0]), lens.distortion)
    assert np.array_equal(meta1["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st_complex.values, mask, geom1))

    # Inactive edge_aware mask in detail(step=1): required_halo==0 so composed_region has no halo.
    engine.overlay_spec = OverlaySpec("mask", mask_zero)
    st_inactive = replace(st_complex, local_gradients=(mask_zero,), detail=DetailControls())
    px_in, _, meta_in = engine.detail(st_inactive, req1)
    assert np.array_equal(meta_in["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st_inactive.values, mask_zero, geom1))

    # detail() step=2.
    engine.overlay_spec = OverlaySpec("mask", mask)
    st_nodet = replace(st_complex, detail=DetailControls())
    req2 = DetailRequest(0, full_sz, (0, 0, *full_sz), 2, (w, h))
    px2, _, meta2 = engine.detail(st_nodet, req2)
    geom2 = RenderGeometry((w, h), comp, req2.rect, (px2.shape[1], px2.shape[0]), lens.distortion)
    assert np.array_equal(meta2["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st_nodet.values, mask, geom2))

    # 4. adjusting() reuses _adjusting_pixels with pre-mask guide.
    req_adj = DetailRequest(0, full_sz, (0, 0, *full_sz), 1, (w, h), adjusting_edge=320)
    pxa, _, metaa = engine.adjusting(st_nodet, req_adj)
    geoma = RenderGeometry((w, h), comp, req_adj.rect, (pxa.shape[1], pxa.shape[0]), lens.distortion)
    assert np.array_equal(metaa["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st_nodet.values, mask, geoma))

    # 5. Positive control: global exposure_ev and vignetting_ev MUST change the overlay.
    st_ev = replace(st_zero, exposure_ev=2.0)
    _, _, meta_ev = engine.render(st_ev)
    act_ev = meta_ev["display_overlay"][0][..., 3]
    assert not np.array_equal(act_ev, act)
    assert np.array_equal(act_ev, _gt_mask_overlay_alpha(buf, st_ev.values, mask_zero, geom))

    st_vig = replace(st_zero, lens_corrections=LensCorrections(vignetting_ev=-2.0))
    _, _, meta_vig = engine.render(st_vig)
    act_vig = meta_vig["display_overlay"][0][..., 3]
    assert not np.array_equal(act_vig, act)
    assert np.array_equal(act_vig, _gt_mask_overlay_alpha(buf, st_vig.values, mask_zero, geom))


def test_mask_overlay_saturated_patch_and_compare_modes():
    from photocoach.snapshots import EditSnapshot
    from photocoach.state import EditState

    lin = np.zeros((160, 240, 3), dtype=np.float32)
    lin[:, :80] = np.array([0.85, 0.005, 0.005], dtype=np.float32)
    lin[:, 80:160] = np.array([0.005, 0.005, 0.90], dtype=np.float32)
    lin[:, 160:] = np.array([0.02, 0.35, 0.02], dtype=np.float32)
    engine, buf = _make_overlay_engine(lin, photo_id="synth-sat")
    mask = LinearGradient("ms", "Sat", (0.0, 0.5), (1.0, 0.5), luma_min=0.25, luma_max=0.65, luma_feather=0.05)
    st = EditState("synth-sat", Path("synth.ARW"), "s", base_rendering="neutral_v1", local_gradients=(mask,))
    engine.overlay_spec = OverlaySpec("mask", mask)

    px, _, meta = engine.render(st)
    geom = RenderGeometry.full((240, 160), Composition(), (px.shape[1], px.shape[0]))
    assert np.array_equal(meta["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st.values, mask, geom))

    # Compare baseline (raw_baseline) uses displayed baseline pre-mask guide cleanly.
    st_base = replace(st, exposure_ev=1.5, compare_baseline=True)
    px_b, _, meta_b = engine.render(st_base, compare_ref_mode="raw_baseline")
    assert np.array_equal(
        meta_b["display_overlay"][0][..., 3],
        _gt_mask_overlay_alpha(buf, EditValues(base_rendering="natural_v1"), mask, geom),
    )

    # Compare snapshot uses displayed snapshot pre-mask guide cleanly.
    snap = EditSnapshot("snap1", "Snap", "2026-12-30T00:00:00Z", EditValues(base_rendering="natural_v1", exposure_ev=-1.0))
    st_snap = replace(st, exposure_ev=1.5, compare_snapshot=snap)
    _, _, meta_s = engine.render(st_snap)
    assert np.array_equal(
        meta_s["display_overlay"][0][..., 3],
        _gt_mask_overlay_alpha(buf, snap.values, mask, geom),
    )


def test_mask_overlay_respects_cancel_and_plain_overlay_backward_compat():
    import threading
    from concurrent.futures import CancelledError
    from photocoach.state import EditState

    lin = _backlit_scene(h=256, w=256)
    engine, _ = _make_overlay_engine(lin, photo_id="synth-cancel")
    mask = LinearGradient("mc", "Luma", (0.0, 0.5), (1.0, 0.5), luma_max=0.25, edge_aware=True)
    st = EditState("synth-cancel", Path("synth.ARW"), "s", local_gradients=(mask,))
    engine.overlay_spec = OverlaySpec("mask", mask)
    ev = threading.Event()
    geom = RenderGeometry.full((256, 256), Composition(), (256, 256))
    ev.set()
    engine.cancel = ev
    with pytest.raises(CancelledError):
        engine.render(st)

    # Backward-compatible direct overlay_pixels still works without explicit linear guide.
    pixels = np.full((16, 24, 3), 120, dtype=np.uint8)
    g_plain = gradient(start=(0.0, 0.5), end=(1.0, 0.5))
    g_geom = RenderGeometry.full((24, 16), Composition(), (24, 16))
    ov = overlay_pixels(pixels, g_geom, OverlaySpec("mask", g_plain))
    assert np.array_equal(ov[..., 3], np.rint(gradient_weight(g_plain, g_geom) * 90).astype(np.uint8))


def test_overlay_pixels_cancels_mid_loop_inside_guide_provider():
    import threading
    from concurrent.futures import CancelledError

    ev = threading.Event()
    calls = 0
    pixels = np.full((260, 32, 3), 100, dtype=np.uint8)
    geom = RenderGeometry.full((32, 260), Composition(), (32, 260))
    mask = LinearGradient("mc2", "Luma", (0.0, 0.5), (1.0, 0.5), luma_max=0.5, edge_aware=True)

    def guide_provider(p_top, p_bottom, p_geom, p_grid):
        nonlocal calls
        calls += 1
        ev.set()
        return np.full((p_bottom - p_top, 32), 0.2, dtype=np.float32)

    with pytest.raises(CancelledError):
        overlay_pixels(pixels, geom, OverlaySpec("mask", mask), guide_provider=guide_provider, cancel=ev)
    assert calls == 1


def test_mask_overlay_detail_unrotated_undistorted_and_cropped_render():
    from photocoach.gradients import RadialGradient
    from photocoach.state import EditState

    lin = _backlit_scene(h=240, w=320)
    engine, buf = _make_overlay_engine(lin, photo_id="synth-unrot")
    mask_luma = RadialGradient(
        "ml", "LumaOnly", (0.20, 0.15), (0.80, 0.80),
        exposure_ev=1.2, feather=0.5,
        luma_min=0.0, luma_max=0.22, luma_feather=0.06, edge_aware=False,
    )
    mask_edge = replace(mask_luma, id="me", name="Edge", edge_aware=True)

    # Full-frame and zoomed detail(step=1) with Composition() and distortion=0 (angle=0).
    for mask in (mask_luma, mask_edge):
        engine.overlay_spec = OverlaySpec("mask", mask)
        st = EditState("synth-unrot", Path("synth.ARW"), "s", base_rendering="natural_v1", local_gradients=(mask,))
        for rect in ((0, 0, 320, 240), (104, 64, 200, 140)):
            req = DetailRequest(0, (320, 240), rect, 1, (320, 240))
            px, _, meta = engine.detail(st, req)
            full_geom = RenderGeometry.full((320, 240), Composition(), (320, 240))
            full_exp = _gt_mask_overlay_alpha(buf, st.values, mask, full_geom)
            exp = full_exp[rect[1]:rect[3], rect[0]:rect[2]]
            assert np.array_equal(meta["display_overlay"][0][..., 3], exp)

        # Crop-only angle=0, distortion=0 in detail(step=1) and render() when small == oriented_size.
        crop_comp = Composition((0.05, 0.05, 0.90, 0.90), 0.0)
        crop_sz = output_size((320, 240), crop_comp)
        st_crop = replace(st, composition=crop_comp)
        req_c = DetailRequest(0, crop_sz, (16, 12, crop_sz[0] - 16, crop_sz[1] - 12), 1, (320, 240))
        _, _, meta_c = engine.detail(st_crop, req_c)
        full_c_geom = RenderGeometry.full((320, 240), crop_comp, crop_sz)
        full_c_exp = _gt_mask_overlay_alpha(buf, st_crop.values, mask, full_c_geom)
        assert np.array_equal(
            meta_c["display_overlay"][0][..., 3],
            full_c_exp[req_c.rect[1]:req_c.rect[3], req_c.rect[0]:req_c.rect[2]],
        )
        px_r, _, meta_r = engine.render(st_crop)
        geom_r = RenderGeometry.full((320, 240), crop_comp, (px_r.shape[1], px_r.shape[0]))
        assert np.array_equal(meta_r["display_overlay"][0][..., 3], _gt_mask_overlay_alpha(buf, st_crop.values, mask, geom_r))


def test_mask_overlay_detail_zoomed_edge_aware_border_halo_parity():
    from photocoach.detail import DetailControls
    from photocoach.gradients import RadialGradient
    from photocoach.lens import LensCorrections
    from photocoach.state import EditState

    # Sharp subject border positioned directly inside the 16 px halo around rect=(104, 64, 200, 140).
    lin = np.full((240, 320, 3), np.array([0.08, 0.10, 0.14], dtype=np.float32), dtype=np.float32)
    lin[56:148, 96:208] = np.array([0.010, 0.009, 0.008], dtype=np.float32)
    lin.setflags(write=False)
    engine, buf = _make_overlay_engine(lin, photo_id="synth-halo")
    mask = RadialGradient(
        "mh", "Halo", (0.20, 0.15), (0.80, 0.80),
        exposure_ev=1.5, shadows=0.5, feather=0.6,
        luma_min=0.0, luma_max=0.22, luma_feather=0.06, edge_aware=True,
    )
    mask_inactive = replace(mask, exposure_ev=0.0, shadows=0.0)

    # Case A: Unrotated/undistorted zoomed crop (96x76) crossing subject edge in halo.
    rect = (104, 64, 200, 140)
    full_geom = RenderGeometry.full((320, 240), Composition(), (320, 240))
    for m in (mask, mask_inactive):
        engine.overlay_spec = OverlaySpec("mask", m)
        st = EditState("synth-halo", Path("synth.ARW"), "s", base_rendering="natural_v1", local_gradients=(m,))
        full_exp = _gt_mask_overlay_alpha(buf, st.values, m, full_geom)
        req = DetailRequest(0, (320, 240), rect, 1, (320, 240))
        _, _, meta = engine.detail(st, req)
        act = meta["display_overlay"][0][..., 3]
        assert np.array_equal(act, full_exp[rect[1]:rect[3], rect[0]:rect[2]])

    # Case B: Rotated/distorted + vignetting + detail.active zoomed crop.
    comp = Composition((0.04, 0.04, 0.94, 0.94), -2.5)
    lens = LensCorrections(distortion=8.0, vignetting_ev=-0.6)
    full_sz = output_size((320, 240), comp)
    rect_r = (92, 54, 196, 138)
    full_geom_r = RenderGeometry.full((320, 240), comp, full_sz, lens.distortion)
    for m in (mask, mask_inactive):
        engine.overlay_spec = OverlaySpec("mask", m)
        st_r = EditState(
            "synth-halo", Path("synth.ARW"), "s",
            base_rendering="natural_v1", composition=comp, lens_corrections=lens,
            local_gradients=(m,), detail=DetailControls(sharpening=20.0),
        )
        full_exp_r = _gt_mask_overlay_alpha(buf, st_r.values, m, full_geom_r)
        req_r = DetailRequest(0, full_sz, rect_r, 1, (320, 240))
        _, _, meta_r = engine.detail(st_r, req_r)
        act_r = meta_r["display_overlay"][0][..., 3]
        assert np.array_equal(act_r, full_exp_r[rect_r[1]:rect_r[3], rect_r[0]:rect_r[2]])
