"""Immutable manual gradients and explicit source-coordinate sampling contexts."""
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
import math
import re
import numpy as np
from .lens import map_to_source, map_from_source
from .composition import Composition, canvas_size, crop_bounds, output_size

MAX_STROKES_PER_MASK = 64
MAX_POINTS_PER_STROKE = 512
MIN_BRUSH_RADIUS = 0.005
MAX_BRUSH_RADIUS = 0.35
DEFAULT_BRUSH_RADIUS = 0.06
DEFAULT_BRUSH_FEATHER = 0.5
MASK_EDGE_RADIUS = 8
MASK_EDGE_EPS = 0.0012
MASK_EDGE_HALO_PX = 16
DEFAULT_LUMA_FEATHER = 0.15
_MASK_GUIDE_KEYS = frozenset(("luma_min", "luma_max", "luma_feather", "edge_aware"))


def number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Expected a finite number from {low:g} to {high:g}.")
    return float(value)


@dataclass(frozen=True)
class LinearGradient:
    id: str
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    enabled: bool = True
    inverted: bool = False
    exposure_ev: float = 0.
    highlights: float = 0.
    shadows: float = 0.
    warmth: float = 0.
    luma_min: float = 0.0
    luma_max: float = 1.0
    luma_feather: float = DEFAULT_LUMA_FEATHER
    edge_aware: bool = False

    def _validate_base(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", self.id):
            raise ValueError("Invalid gradient ID.")
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 40 or any(ord(c)<32 for c in self.name):
            raise ValueError("Gradient names require 1–40 printable characters.")
        object.__setattr__(self, "name", self.name.strip())
        if type(self.enabled) is not bool or type(self.inverted) is not bool or type(self.edge_aware) is not bool:
            raise ValueError("Gradient switches must be boolean.")
        for key, limit in (("exposure_ev",3),("highlights",1),("shadows",1),("warmth",1)):
            object.__setattr__(self,key,number(getattr(self,key),-limit,limit))
        for key in ("luma_min", "luma_max", "luma_feather"):
            object.__setattr__(self, key, number(getattr(self, key), 0, 1))
        if self.luma_min > self.luma_max:
            raise ValueError("Luminance range minimum cannot exceed maximum.")

    def __post_init__(self):
        self._validate_base()
        for key in ("start", "end"):
            point = getattr(self, key)
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError("A gradient endpoint needs two coordinates.")
            object.__setattr__(self, key, tuple(number(v,0,1) for v in point))
        if math.dist(self.start, self.end) < 1e-5:
            raise ValueError("Drag farther to create a gradient transition.")

    @property
    def active(self):
        return self.enabled and bool(self.exposure_ev or self.highlights or self.shadows or self.warmth)

    @property
    def has_luma_range(self):
        return self.luma_min > 0.0 or self.luma_max < 1.0

    @property
    def uses_image_guide(self):
        return self.has_luma_range or self.edge_aware

    def _guide_dict(self):
        extra = {}
        if self.has_luma_range or self.luma_feather != DEFAULT_LUMA_FEATHER:
            extra["luma_min"] = self.luma_min
            extra["luma_max"] = self.luma_max
            extra["luma_feather"] = self.luma_feather
        if self.edge_aware:
            extra["edge_aware"] = True
        return extra

    def to_dict(self):
        return dict(id=self.id,name=self.name,start=list(self.start),end=list(self.end),
                    enabled=self.enabled,inverted=self.inverted,exposure_ev=self.exposure_ev,
                    highlights=self.highlights,shadows=self.shadows,
                    **({"warmth":self.warmth} if self.warmth else {}),
                    **self._guide_dict())

    @classmethod
    def from_dict(cls,value):
        base = {"id","name","start","end","enabled","inverted","exposure_ev","highlights","shadows"}
        if not isinstance(value,dict) or not (base <= set(value) <= (base | {"warmth"} | _MASK_GUIDE_KEYS)):
            raise ValueError("Invalid gradient parameters.")
        return cls(**value)


@dataclass(frozen=True)
class RadialGradient(LinearGradient):
    """An ellipse whose opposite bounding corners use original-image coordinates."""
    feather: float = .5
    angle: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if any(abs(a-b)<1e-5 for a,b in zip(self.start,self.end)):
            raise ValueError("Drag wider and taller to create a radial mask.")
        object.__setattr__(self,'feather',number(self.feather,0,1))
        object.__setattr__(self,'angle',number(self.angle,-90,90))

    def to_dict(self):
        d = dict(super().to_dict(),kind='radial',feather=self.feather)
        if self.angle:
            d['angle'] = self.angle
        return d

    @classmethod
    def from_dict(cls,value):
        required={'id','name','start','end','enabled','inverted','exposure_ev','highlights','shadows','kind','feather'}
        if not isinstance(value,dict) or not (required <= set(value) <= (required | {'warmth','angle'} | _MASK_GUIDE_KEYS)) or value.get('kind')!='radial':
            raise ValueError('Invalid radial mask parameters.')
        return cls(**{k:v for k,v in value.items() if k!='kind'})


@dataclass(frozen=True)
class BrushStroke:
    """One bounded paint or erase polyline in original-oriented [0, 1] coordinates."""
    points: tuple[tuple[float, float], ...]
    radius: float = DEFAULT_BRUSH_RADIUS
    feather: float = DEFAULT_BRUSH_FEATHER
    erase: bool = False

    def __post_init__(self):
        if not isinstance(self.points, (tuple, list)) or not 1 <= len(self.points) <= MAX_POINTS_PER_STROKE:
            raise ValueError(f"A brush stroke requires 1–{MAX_POINTS_PER_STROKE} points.")
        normalized = []
        for point in self.points:
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError("Each brush stroke point needs two coordinates.")
            normalized.append((number(point[0], 0, 1), number(point[1], 0, 1)))
        object.__setattr__(self, "points", tuple(normalized))
        object.__setattr__(self, "radius", number(self.radius, MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS))
        object.__setattr__(self, "feather", number(self.feather, 0, 1))
        if type(self.erase) is not bool:
            raise ValueError("Brush erase flag must be boolean.")

    def to_dict(self):
        return {
            "points": [[x, y] for x, y in self.points],
            "radius": self.radius,
            "feather": self.feather,
            "erase": self.erase,
        }

    @classmethod
    def from_dict(cls, value):
        required = {"points", "radius", "feather", "erase"}
        if (not isinstance(value, dict) or set(value) != required
                or not isinstance(value["points"], list)
                or not all(isinstance(p, list) for p in value["points"])):
            raise ValueError("Invalid brush stroke parameters.")
        return cls(**value)


@dataclass(frozen=True)
class BrushMask(LinearGradient):
    """Non-destructive painted/erased mask in original-oriented normalized coordinates."""
    start: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (1.0, 1.0)
    strokes: tuple[BrushStroke, ...] = ()

    def __post_init__(self):
        self._validate_base()
        if (not isinstance(self.strokes, tuple)
                or not 1 <= len(self.strokes) <= MAX_STROKES_PER_MASK
                or any(not isinstance(s, BrushStroke) for s in self.strokes)):
            raise ValueError(f"A brush mask requires 1–{MAX_STROKES_PER_MASK} valid brush strokes.")
        xs = [p[0] for stroke in self.strokes for p in stroke.points]
        ys = [p[1] for stroke in self.strokes for p in stroke.points]
        object.__setattr__(self, "start", (min(xs), min(ys)))
        object.__setattr__(self, "end", (max(xs), max(ys)))

    def to_dict(self):
        return dict(
            id=self.id, name=self.name, kind="brush",
            strokes=[s.to_dict() for s in self.strokes],
            enabled=self.enabled, inverted=self.inverted,
            exposure_ev=self.exposure_ev, highlights=self.highlights,
            shadows=self.shadows,
            **({"warmth": self.warmth} if self.warmth else {}),
            **self._guide_dict(),
        )

    @classmethod
    def from_dict(cls, value):
        required = {"id", "name", "kind", "strokes", "enabled", "inverted", "exposure_ev", "highlights", "shadows"}
        if (not isinstance(value, dict)
                or not (required <= set(value) <= (required | {"warmth"} | _MASK_GUIDE_KEYS))
                or value.get("kind") != "brush"
                or not isinstance(value.get("strokes"), list)):
            raise ValueError("Invalid brush mask parameters.")
        strokes = tuple(BrushStroke.from_dict(s) for s in value["strokes"])
        fields = {k: v for k, v in value.items() if k not in ("kind", "strokes")}
        return cls(**fields, strokes=strokes)


def gradient_from_dict(value):
    if isinstance(value,dict) and value.get('kind')=='radial':
        return RadialGradient.from_dict(value)
    if isinstance(value,dict) and value.get('kind')=='brush':
        return BrushMask.from_dict(value)
    return LinearGradient.from_dict(value)


def validate_gradients(items):
    if not isinstance(items,tuple) or len(items)>4 or any(not isinstance(g,LinearGradient) for g in items):
        raise ValueError("Use up to four immutable local masks.")
    if len({g.id for g in items})!=len(items) or len({g.name.casefold() for g in items})!=len(items):
        raise ValueError("Gradient IDs and names must be unique.")
    return items


@dataclass(frozen=True)
class RenderGeometry:
    source_size: tuple[int,int]
    composition: Composition
    rect: tuple[float,float,float,float]
    target_size: tuple[int,int]
    distortion: float = 0.

    def __post_init__(self):
        if len(self.source_size)!=2 or any(type(v) is not int or v<1 for v in self.source_size):
            raise ValueError("Invalid original image size.")
        if len(self.target_size)!=2 or any(type(v) is not int or v<1 for v in self.target_size):
            raise ValueError("Invalid sample grid size.")
        w,h=output_size(self.source_size,self.composition)
        if len(self.rect)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in self.rect):
            raise ValueError("Invalid sample region.")
        l,t,r,b=self.rect
        if not (0<=l<r<=w and 0<=t<b<=h):
            raise ValueError("Sample region is outside the photo.")

    @classmethod
    def full(cls,source_size,composition,target_size,distortion=0.):
        return cls(tuple(source_size),composition,(0,0,*output_size(source_size,composition)),tuple(target_size),distortion)

    def rows(self,top,bottom):
        l,t,r,b=self.rect
        height=self.target_size[1]
        return replace(self,rect=(l,t+(b-t)*top/height,r,t+(b-t)*bottom/height),
                       target_size=(self.target_size[0],bottom-top))

    def subrect(self, left: int, top: int, right: int, bottom: int) -> "RenderGeometry":
        """Return a sub-geometry spanning [left:right, top:bottom] inside target_size."""
        tw, th = self.target_size
        if (
            isinstance(left, bool) or isinstance(top, bool)
            or isinstance(right, bool) or isinstance(bottom, bool)
            or not (0 <= left < right <= tw and 0 <= top < bottom <= th)
        ):
            raise ValueError("Subregion is outside the sample grid.")
        l, t, r, b = self.rect
        dx = (r - l) / tw
        dy = (b - t) / th
        return replace(
            self,
            rect=(
                l if left == 0 else l + dx * left,
                t if top == 0 else t + dy * top,
                r if right == tw else l + dx * right,
                b if bottom == th else t + dy * bottom,
            ),
            target_size=(right - left, bottom - top),
        )

    def source_grid(self, *, scratch=None, out=None):
        """Original pixel-center coordinates, before decoder-resolution scaling."""
        l, t, r, b = self.rect
        tw, th = self.target_size
        cl, ct, _, _ = crop_bounds(self.source_size, self.composition)
        cw, ch = canvas_size(self.source_size, self.composition.angle)
        x = cl + l + (np.arange(tw, dtype=np.float64) + .5) * (r - l) / tw - cw / 2
        y = ct + t + (np.arange(th, dtype=np.float64) + .5) * (b - t) / th - ch / 2
        a = math.radians(self.composition.angle)
        c, s = math.cos(a), math.sin(a)
        out_x, out_y = (None, None) if out is None else out
        if scratch is not None and self.distortion:
            shape = (th, tw)
            if out_x is not None and out_y is not None:
                np.add((c * x)[None, :], (s * y)[:, None], out=out_x)
                out_x += self.source_size[0] / 2
                np.add((-s * x)[None, :], (c * y)[:, None], out=out_y)
                out_y += self.source_size[1] / 2
                return map_to_source(
                    out_x, out_y, self.source_size, self.distortion,
                    out_x=out_x, out_y=out_y, scratch=scratch,
                )
            with scratch.stage():
                gx = scratch.get("map_gx", shape, np.float64)
                gy = scratch.get("map_gy", shape, np.float64)
                np.add((c * x)[None, :], (s * y)[:, None], out=gx)
                gx += self.source_size[0] / 2
                np.add((-s * x)[None, :], (c * y)[:, None], out=gy)
                gy += self.source_size[1] / 2
                return map_to_source(
                    gx, gy, self.source_size, self.distortion,
                    scratch=scratch,
                )
        if out is not None and not self.distortion:
            np.add((c * x)[None, :], (s * y)[:, None], out=out_x)
            out_x += self.source_size[0] / 2
            np.add((-s * x)[None, :], (c * y)[:, None], out=out_y)
            out_y += self.source_size[1] / 2
            return out_x, out_y
        rx, ry = map_to_source(
            c * x[None, :] + s * y[:, None] + self.source_size[0] / 2,
            -s * x[None, :] + c * y[:, None] + self.source_size[1] / 2,
            self.source_size,
            self.distortion,
        )
        if out is not None:
            np.copyto(out_x, rx)
            np.copyto(out_y, ry)
            return out_x, out_y
        return rx, ry


_DEFAULT_SOURCE_GRID = RenderGeometry.source_grid


def source_point(point,source_size,composition,*,inverse=False,distortion=0.):
    """Map a composed canvas pixel center to original pixels, or reverse it."""
    cw,ch=canvas_size(source_size,composition.angle)
    cl,ct,_,_=crop_bounds(source_size,composition)
    a=math.radians(composition.angle); c,s=math.cos(a),math.sin(a)
    if inverse:
        point=map_from_source(point,source_size,distortion)
        if point is None:
            return None
        x,y=point[0]-source_size[0]/2,point[1]-source_size[1]/2
        return (c*x-s*y+cw/2-cl,s*x+c*y+ch/2-ct)
    x,y=point[0]+cl-cw/2,point[1]+ct-ch/2
    return map_to_source(c*x+s*y+source_size[0]/2,-s*x+c*y+source_size[1]/2,source_size,distortion)


def _brush_weight_strip(
    gradient: BrushMask,
    sx: np.ndarray,
    sy: np.ndarray,
    source_size: tuple[int, int],
    *,
    scratch=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a BrushMask on one bounded row strip in original-pixel coordinates."""
    w, h = source_size
    ref = float(min(w, h))
    shape = sx.shape
    if scratch is not None:
        sx_f = scratch.get("gb_sxf", shape, np.float32)
        sy_f = scratch.get("gb_syf", shape, np.float32)
        np.copyto(sx_f, sx, casting="unsafe")
        np.copyto(sy_f, sy, casting="unsafe")
    else:
        sx_f = np.asarray(sx, dtype=np.float32)
        sy_f = np.asarray(sy, dtype=np.float32)
    sx_min = float(sx_f.min())
    sx_max = float(sx_f.max())
    sy_min = float(sy_f.min())
    sy_max = float(sy_f.max())
    if out is None:
        weight = np.zeros(sx_f.shape, dtype=np.float32)
    else:
        weight = out
        weight.fill(np.float32(0.0))
    mask_box = scratch.get("gb_box", shape, np.bool_) if scratch is not None else np.empty(shape, dtype=np.bool_)
    tmp_box = scratch.get("gb_tmpb", shape, np.bool_) if scratch is not None else np.empty(shape, dtype=np.bool_)
    for stroke in gradient.strokes:
        r_px = np.float32(max(1e-6, stroke.radius * ref))
        r_px2 = np.float32(r_px * r_px)
        pad = float(r_px) + 1e-3
        px = [p[0] * w for p in stroke.points]
        py = [p[1] * h for p in stroke.points]
        x0, x1 = min(px) - pad, max(px) + pad
        y0, y1 = min(py) - pad, max(py) + pad
        if sx_max < x0 or sx_min > x1 or sy_max < y0 or sy_min > y1:
            continue
        np.greater_equal(sx_f, np.float32(x0), out=mask_box)
        np.less_equal(sx_f, np.float32(x1), out=tmp_box)
        mask_box &= tmp_box
        np.greater_equal(sy_f, np.float32(y0), out=tmp_box)
        mask_box &= tmp_box
        np.less_equal(sy_f, np.float32(y1), out=tmp_box)
        mask_box &= tmp_box
        rows_any = np.any(mask_box, axis=1)
        if not rows_any.any():
            continue
        cols_any = np.any(mask_box, axis=0)
        r_lo = int(np.argmax(rows_any))
        r_hi = int(len(rows_any) - np.argmax(rows_any[::-1]))
        c_lo = int(np.argmax(cols_any))
        c_hi = int(len(cols_any) - np.argmax(cols_any[::-1]))
        sub_sx = sx_f[r_lo:r_hi, c_lo:c_hi]
        sub_sy = sy_f[r_lo:r_hi, c_lo:c_hi]
        sub_shape = sub_sx.shape
        sub_sx_min = float(sub_sx.min())
        sub_sx_max = float(sub_sx.max())
        sub_sy_min = float(sub_sy.min())
        sub_sy_max = float(sub_sy.max())
        if scratch is not None:
            min_d2 = scratch.get("gb_md2", sub_shape, np.float32)
            dx = scratch.get("gb_dx", sub_shape, np.float32)
            dy = scratch.get("gb_dy", sub_shape, np.float32)
            t_buf = scratch.get("gb_tb", sub_shape, np.float32)
            d2 = scratch.get("gb_d2", sub_shape, np.float32)
            min_d2.fill(np.inf)
        else:
            min_d2 = np.full(sub_shape, np.inf, dtype=np.float32)
            dx = np.empty(sub_shape, dtype=np.float32)
            dy = np.empty(sub_shape, dtype=np.float32)
            t_buf = np.empty(sub_shape, dtype=np.float32)
            d2 = np.empty(sub_shape, dtype=np.float32)
        if len(px) == 1:
            ax, ay = np.float32(px[0]), np.float32(py[0])
            np.subtract(sub_sx, ax, out=dx)
            np.subtract(sub_sy, ay, out=dy)
            np.multiply(dx, dx, out=d2)
            np.multiply(dy, dy, out=t_buf)
            d2 += t_buf
            np.minimum(min_d2, d2, out=min_d2)
        else:
            for i in range(len(px) - 1):
                ax_f, ay_f = px[i], py[i]
                bx_f, by_f = px[i + 1], py[i + 1]
                if (sub_sx_max < min(ax_f, bx_f) - pad or sub_sx_min > max(ax_f, bx_f) + pad
                        or sub_sy_max < min(ay_f, by_f) - pad or sub_sy_min > max(ay_f, by_f) + pad):
                    continue
                ax, ay = np.float32(ax_f), np.float32(ay_f)
                bx, by = np.float32(bx_f), np.float32(by_f)
                vx, vy = np.float32(bx - ax), np.float32(by - ay)
                len2 = float(vx) * float(vx) + float(vy) * float(vy)
                np.subtract(sub_sx, ax, out=dx)
                np.subtract(sub_sy, ay, out=dy)
                if len2 > 1e-12:
                    np.multiply(dx, vx, out=t_buf)
                    np.multiply(dy, vy, out=d2)
                    t_buf += d2
                    t_buf *= np.float32(1.0 / len2)
                    np.clip(t_buf, np.float32(0.0), np.float32(1.0), out=t_buf)
                    np.multiply(t_buf, vx, out=d2)
                    dx -= d2
                    np.multiply(t_buf, vy, out=d2)
                    dy -= d2
                np.multiply(dx, dx, out=d2)
                np.multiply(dy, dy, out=t_buf)
                d2 += t_buf
                np.minimum(min_d2, d2, out=min_d2)
        if stroke.feather > 0.0:
            outside = min_d2 >= r_px2
            np.minimum(min_d2, r_px2, out=min_d2)
            np.sqrt(min_d2, out=min_d2)
            min_d2 /= r_px
            inner = np.float32(1.0 - stroke.feather)
            inv_f = np.float32(1.0 / stroke.feather)
            min_d2 -= inner
            min_d2 *= inv_f
            np.clip(min_d2, np.float32(0.0), np.float32(1.0), out=min_d2)
            np.multiply(min_d2, np.float32(-2.0), out=t_buf)
            t_buf += np.float32(3.0)
            np.multiply(min_d2, min_d2, out=d2)
            d2 *= t_buf
            np.subtract(np.float32(1.0), d2, out=d2)
            d2[outside] = np.float32(0.0)
            alpha = d2
        else:
            alpha = (min_d2 <= r_px2).astype(np.float32)
        sub_w = weight[r_lo:r_hi, c_lo:c_hi]
        if stroke.erase:
            np.subtract(np.float32(1.0), alpha, out=t_buf)
            sub_w *= t_buf
        else:
            np.maximum(sub_w, alpha, out=sub_w)
    if gradient.inverted:
        np.subtract(np.float32(1.0), weight, out=weight)
    return weight


def gradient_weight(gradient, geometry, grid=None, *, scratch=None, out=None):
    sx, sy = (geometry.source_grid(scratch=scratch) if grid is None else grid)
    w, h = geometry.source_size
    if isinstance(gradient, BrushMask):
        if sx.shape[0] <= 296:
            return _brush_weight_strip(gradient, sx, sy, (w, h), scratch=scratch, out=out)
        weight = np.empty(sx.shape, dtype=np.float32) if out is None else out
        for top in range(0, sx.shape[0], 128):
            bottom = min(sx.shape[0], top + 128)
            _brush_weight_strip(
                gradient, sx[top:bottom], sy[top:bottom], (w, h),
                scratch=scratch, out=weight[top:bottom],
            )
        return weight
    if isinstance(gradient, RadialGradient):
        cx = (gradient.start[0] + gradient.end[0]) * w / 2
        cy = (gradient.start[1] + gradient.end[1]) * h / 2
        rx = abs(gradient.end[0] - gradient.start[0]) * w / 2
        ry = abs(gradient.end[1] - gradient.start[1]) * h / 2
        shape = sx.shape
        if scratch is not None:
            weight = np.empty(shape, dtype=np.float32) if out is None else out
            has_rot = bool(gradient.angle)
            if has_rot:
                rad = math.radians(gradient.angle)
                ca, sa = math.cos(rad), math.sin(rad)
            sub_h = 64
            for st in range(0, shape[0], sub_h):
                en = min(shape[0], st + sub_h)
                ch_shape = (en - st, shape[1])
                dx = scratch.get("gw_dx", ch_shape, np.float64)
                dy = scratch.get("gw_dy", ch_shape, np.float64)
                tmp64 = scratch.get("gw_tmp64", ch_shape, np.float64)
                np.subtract(sx[st:en], cx, out=dx)
                np.subtract(sy[st:en], cy, out=dy)
                if has_rot:
                    # Preserve exact ca*dx + sa*dy and -sa*dx + ca*dy without extra full allocations.
                    dx_rot = scratch.get("gw_dxr", ch_shape, np.float64)
                    np.multiply(ca, dx, out=dx_rot)
                    np.multiply(sa, dy, out=tmp64)
                    dx_rot += tmp64
                    np.multiply(-sa, dx, out=dx)
                    np.multiply(ca, dy, out=tmp64)
                    dx += tmp64
                    dy, dx = dx, dx_rot
                dx /= rx
                dx *= dx
                dy /= ry
                dy *= dy
                dx += dy
                np.sqrt(dx, out=dx)
                radius = dx
                w_sub = weight[st:en]
                if gradient.feather:
                    t = scratch.get("gw_t", ch_shape, np.float32)
                    tmp32 = scratch.get("gw_t32", ch_shape, np.float32)
                    radius -= (1 - gradient.feather)
                    radius /= gradient.feather
                    np.clip(radius, 0, 1, out=radius)
                    np.copyto(t, radius, casting="unsafe")
                    np.multiply(np.float32(6), t, out=tmp32)
                    tmp32 -= np.float32(15)
                    tmp32 *= t
                    tmp32 += np.float32(10)
                    np.multiply(t, t, out=w_sub)
                    w_sub *= t
                    w_sub *= tmp32
                    np.subtract(np.float32(1), w_sub, out=w_sub)
                    np.clip(w_sub, np.float32(0), np.float32(1), out=w_sub)
                else:
                    mask_r = scratch.get("gw_m", ch_shape, np.bool_)
                    np.less_equal(radius, 1, out=mask_r)
                    np.copyto(w_sub, mask_r, casting="unsafe")
        else:
            dx, dy = sx - cx, sy - cy
            if gradient.angle:
                rad = math.radians(gradient.angle)
                ca, sa = math.cos(rad), math.sin(rad)
                dx, dy = ca * dx + sa * dy, -sa * dx + ca * dy
            radius = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
            if gradient.feather:
                t = np.clip((radius - (1 - gradient.feather)) / gradient.feather, 0, 1).astype(np.float32)
                weight = np.clip(
                    np.float32(1) - t * t * t * (t * (np.float32(6) * t - np.float32(15)) + np.float32(10)),
                    np.float32(0),
                    np.float32(1),
                )
            else:
                weight = (radius <= 1).astype(np.float32)
            if out is not None:
                np.copyto(out, weight)
                weight = out
        if gradient.inverted:
            np.subtract(np.float32(1), weight, out=weight)
        return weight
    ax, ay = gradient.start[0] * w, gradient.start[1] * h
    dx, dy = (gradient.end[0] - gradient.start[0]) * w, (gradient.end[1] - gradient.start[1]) * h
    denom_len2 = dx * dx + dy * dy
    if scratch is not None:
        shape = sx.shape
        weight = np.empty(shape, dtype=np.float32) if out is None else out
        sub_h = 64
        for st in range(0, shape[0], sub_h):
            en = min(shape[0], st + sub_h)
            ch_shape = (en - st, shape[1])
            gx_s = scratch.get("gw_dx", ch_shape, np.float64)
            gy_s = scratch.get("gw_dy", ch_shape, np.float64)
            t = scratch.get("gw_t", ch_shape, np.float32)
            tmp32 = scratch.get("gw_t32", ch_shape, np.float32)
            w_sub = weight[st:en]
            np.subtract(sx[st:en], ax, out=gx_s)
            gx_s *= dx
            np.subtract(sy[st:en], ay, out=gy_s)
            gy_s *= dy
            gx_s += gy_s
            gx_s /= denom_len2
            np.clip(gx_s, 0, 1, out=gx_s)
            np.copyto(t, gx_s, casting="unsafe")
            np.multiply(np.float32(2), t, out=tmp32)
            np.subtract(np.float32(3), tmp32, out=tmp32)
            np.multiply(t, t, out=w_sub)
            w_sub *= tmp32
            if not gradient.inverted:
                np.subtract(np.float32(1), w_sub, out=w_sub)
        return weight
    t = np.clip(((sx - ax) * dx + (sy - ay) * dy) / denom_len2, 0, 1).astype(np.float32)
    t = t * t * (np.float32(3) - np.float32(2) * t)
    res = t if gradient.inverted else np.float32(1) - t
    if out is not None:
        np.copyto(out, res)
        return out
    return res


def perceptual_luma_guide(
    linear_rgb: np.ndarray,
    global_ev: float = 0.0,
    *,
    scratch=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Approximate perceptual luminance [0, 1] in linear-light working space for mask gating."""
    scale = np.float32(2.0 ** global_ev)
    shape = linear_rgb.shape[:2]
    y = np.empty(shape, dtype=np.float32) if out is None else out
    if scratch is not None:
        sub_h = 64
        for st in range(0, shape[0], sub_h):
            en = min(shape[0], st + sub_h)
            ch_shape = (en - st, shape[1])
            tmp = scratch.get("gm_tmp", ch_shape, np.float32)
            ys = y[st:en]
            rs = linear_rgb[st:en]
            np.multiply(np.float32(0.2126), rs[..., 0], out=ys)
            np.multiply(np.float32(0.7152), rs[..., 1], out=tmp)
            ys += tmp
            np.multiply(np.float32(0.0722), rs[..., 2], out=tmp)
            ys += tmp
            ys *= scale
            np.clip(ys, np.float32(0.0), np.float32(1.0), out=ys)
            np.power(ys, np.float32(1.0 / 2.2), out=ys)
        return y
    y[:] = (
        np.float32(0.2126) * linear_rgb[..., 0]
        + np.float32(0.7152) * linear_rgb[..., 1]
        + np.float32(0.0722) * linear_rgb[..., 2]
    ) * scale
    np.clip(y, np.float32(0.0), np.float32(1.0), out=y)
    np.power(y, np.float32(1.0 / 2.2), out=y)
    return y


def _luma_range_weight(
    guide_l: np.ndarray,
    luma_min: float,
    luma_max: float,
    luma_feather: float,
    *,
    scratch=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth perceptual luminance gating window in [0, 1]."""
    shape = guide_l.shape
    res = np.empty(shape, dtype=np.float32) if out is None else out
    feather = float(luma_feather)
    if scratch is not None:
        sub_h = 64
        for st in range(0, shape[0], sub_h):
            en = min(shape[0], st + sub_h)
            ch_shape = (en - st, shape[1])
            g_sub = guide_l[st:en]
            o_sub = res[st:en]
            o_sub.fill(np.float32(1.0))
            t_buf = scratch.get("gm_t", ch_shape, np.float32)
            tmp = scratch.get("gm_tmp", ch_shape, np.float32)
            if luma_min > 0.0:
                if feather > 1e-6:
                    np.subtract(g_sub, np.float32(luma_min - feather), out=t_buf)
                    t_buf /= np.float32(feather)
                    np.clip(t_buf, np.float32(0.0), np.float32(1.0), out=t_buf)
                    np.multiply(np.float32(2.0), t_buf, out=tmp)
                    np.subtract(np.float32(3.0), tmp, out=tmp)
                    t_buf *= t_buf
                    t_buf *= tmp
                    o_sub *= t_buf
                else:
                    o_sub *= (g_sub >= np.float32(luma_min)).astype(np.float32)
            if luma_max < 1.0:
                if feather > 1e-6:
                    np.subtract(np.float32(luma_max + feather), g_sub, out=t_buf)
                    t_buf /= np.float32(feather)
                    np.clip(t_buf, np.float32(0.0), np.float32(1.0), out=t_buf)
                    np.multiply(np.float32(2.0), t_buf, out=tmp)
                    np.subtract(np.float32(3.0), tmp, out=tmp)
                    t_buf *= t_buf
                    t_buf *= tmp
                    o_sub *= t_buf
                else:
                    o_sub *= (g_sub <= np.float32(luma_max)).astype(np.float32)
        return res
    res.fill(np.float32(1.0))
    t_buf = np.empty(shape, dtype=np.float32)
    tmp = np.empty(shape, dtype=np.float32)
    if luma_min > 0.0:
        if feather > 1e-6:
            np.subtract(guide_l, np.float32(luma_min - feather), out=t_buf)
            t_buf /= np.float32(feather)
            np.clip(t_buf, np.float32(0.0), np.float32(1.0), out=t_buf)
            np.multiply(np.float32(2.0), t_buf, out=tmp)
            np.subtract(np.float32(3.0), tmp, out=tmp)
            t_buf *= t_buf
            t_buf *= tmp
            res *= t_buf
        else:
            res *= (guide_l >= np.float32(luma_min)).astype(np.float32)
    if luma_max < 1.0:
        if feather > 1e-6:
            np.subtract(np.float32(luma_max + feather), guide_l, out=t_buf)
            t_buf /= np.float32(feather)
            np.clip(t_buf, np.float32(0.0), np.float32(1.0), out=t_buf)
            np.multiply(np.float32(2.0), t_buf, out=tmp)
            np.subtract(np.float32(3.0), tmp, out=tmp)
            t_buf *= t_buf
            t_buf *= tmp
            res *= t_buf
        else:
            res *= (guide_l <= np.float32(luma_max)).astype(np.float32)
    return res


def _prepare_guided_mask_guide(
    guide_l: np.ndarray,
    radius: int = MASK_EDGE_RADIUS,
    eps: float = MASK_EDGE_EPS,
    *,
    scratch=None,
    mean_out: np.ndarray | None = None,
    denom_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute shared luminance guide statistics once per strip across active edge-aware masks."""
    from .detail import _box_mean_plane

    guide = np.asarray(guide_l, dtype=np.float32)
    shape = guide.shape
    mean_i = _box_mean_plane(guide, radius, scratch=scratch, out=mean_out)
    tmp = scratch.get("gf_tmp", shape, np.float32) if scratch is not None else np.empty(shape, dtype=np.float32)
    np.multiply(guide, guide, out=tmp)
    denom = np.empty(shape, dtype=np.float32) if denom_out is None else denom_out
    _box_mean_plane(tmp, radius, scratch=scratch, out=denom)
    np.multiply(mean_i, mean_i, out=tmp)
    denom -= tmp
    np.maximum(denom, np.float32(0.0), out=denom)
    denom += np.float32(eps)
    return guide, mean_i, denom


def _guided_filter_mask(
    weight: np.ndarray,
    guide_l: np.ndarray,
    radius: int = MASK_EDGE_RADIUS,
    eps: float = MASK_EDGE_EPS,
    *,
    scratch=None,
    precomputed_guide: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Edge-aware mask refinement guided by perceptual image luminance."""
    from .detail import _box_mean_plane

    w = np.asarray(weight, dtype=np.float32)
    shape = w.shape
    if precomputed_guide is None:
        if guide_l is None or np.asarray(guide_l).shape != shape:
            raise ValueError("Guided mask filter requires a luminance guide matching mask shape.")
    dst = np.empty(shape, dtype=np.float32) if out is None else out
    if w.size > 0:
        w_min = float(w.min())
        w_max = float(w.max())
        if w_min == 0.0 and w_max == 0.0:
            dst.fill(np.float32(0.0))
            return dst
        k_val = np.float32(2 * radius + 1)
        if w_min == 1.0 and w_max == 1.0 and k_val * np.float32(1.0 / (2 * radius + 1)) == np.float32(1.0):
            dst.fill(np.float32(1.0))
            return dst

    if precomputed_guide is None:
        guide, mean_i, denom = _prepare_guided_mask_guide(guide_l, radius, eps, scratch=scratch)
    else:
        guide, mean_i, denom = precomputed_guide
    if scratch is not None:
        mean_p = scratch.get("gf_mp", shape, np.float32)
        mean_ip = scratch.get("gf_mip", shape, np.float32)
        a = scratch.get("gf_a", shape, np.float32)
        b = scratch.get("gf_b", shape, np.float32)
        tmp = scratch.get("gf_tmp", shape, np.float32)
    else:
        mean_p = np.empty(shape, dtype=np.float32)
        mean_ip = np.empty(shape, dtype=np.float32)
        a = np.empty(shape, dtype=np.float32)
        b = np.empty(shape, dtype=np.float32)
        tmp = np.empty(shape, dtype=np.float32)
    _box_mean_plane(w, radius, scratch=scratch, out=mean_p)
    np.multiply(guide, w, out=tmp)
    _box_mean_plane(tmp, radius, scratch=scratch, out=mean_ip)
    np.multiply(mean_i, mean_p, out=tmp)
    np.subtract(mean_ip, tmp, out=a)
    a /= denom
    np.multiply(a, mean_i, out=tmp)
    np.subtract(mean_p, tmp, out=b)
    mean_a = mean_p
    mean_b = mean_ip
    _box_mean_plane(a, radius, scratch=scratch, out=mean_a)
    _box_mean_plane(b, radius, scratch=scratch, out=mean_b)
    np.multiply(mean_a, guide, out=dst)
    dst += mean_b
    np.clip(dst, np.float32(0.0), np.float32(1.0), out=dst)
    return dst


def effective_mask_weight(
    gradient,
    geometry,
    grid=None,
    guide_l=None,
    *,
    scratch=None,
    precomputed_guide=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate spatial geometry plus optional luminance range and edge-aware snapping."""
    weight = gradient_weight(gradient, geometry, grid, scratch=scratch, out=out)
    if guide_l is not None:
        if weight.size > 0 and float(weight.min()) == 0.0 and float(weight.max()) == 0.0:
            return weight
        if gradient.has_luma_range:
            lw = scratch.get("gm_lw", weight.shape, np.float32) if scratch is not None else None
            lw_res = _luma_range_weight(
                guide_l, gradient.luma_min, gradient.luma_max, gradient.luma_feather,
                scratch=scratch, out=lw,
            )
            weight *= lw_res
        if gradient.edge_aware:
            weight = _guided_filter_mask(
                weight, guide_l, scratch=scratch, precomputed_guide=precomputed_guide, out=weight,
            )
    return weight


def local_mask_fields(
    gradients,
    geometry,
    highlights,
    shadows,
    grid=None,
    guide_l=None,
    *,
    scratch=None,
    reuse_outputs: bool = False,
):
    """Evaluate tone fields and warmth field together so each active mask runs once."""
    grid = geometry.source_grid(scratch=scratch) if grid is None else grid
    shape = (geometry.target_size[1], geometry.target_size[0])
    if reuse_outputs and scratch is not None:
        ev = scratch.get("lmf_ev", shape, np.float32)
        ev.fill(np.float32(0.0))
        hl = scratch.get("lmf_hl", shape, np.float32)
        hl.fill(np.float32(highlights))
        sh = scratch.get("lmf_sh", shape, np.float32)
        sh.fill(np.float32(shadows))
        w_buf = scratch.get("lmf_w", shape, np.float32)
    else:
        ev = np.zeros(shape, np.float32)
        hl = np.full(shape, highlights, np.float32)
        sh = np.full(shape, shadows, np.float32)
        w_buf = scratch.get("lmf_w", shape, np.float32) if scratch is not None else None
    wf = None
    precomputed = None
    acc_tmp = scratch.get("gm_acc", shape, np.float32) if scratch is not None else np.empty(shape, np.float32)
    k_edge = np.float32(2 * MASK_EDGE_RADIUS + 1)
    edge_ones_exact = k_edge * np.float32(1.0 / (2 * MASK_EDGE_RADIUS + 1)) == np.float32(1.0)
    for g in gradients:
        if not g.active:
            continue
        weight = gradient_weight(g, geometry, grid, scratch=scratch, out=w_buf)
        if weight.size > 0:
            w_min = float(weight.min())
            w_max = float(weight.max())
            if w_min == 0.0 and w_max == 0.0:
                if not reuse_outputs and g.warmth and wf is None:
                    wf = np.zeros(shape, np.float32)
                continue
            if guide_l is not None:
                if g.has_luma_range:
                    lw_buf = scratch.get("gm_lw", shape, np.float32) if scratch is not None else None
                    lw_res = _luma_range_weight(
                        guide_l, g.luma_min, g.luma_max, g.luma_feather,
                        scratch=scratch, out=lw_buf,
                    )
                    weight *= lw_res
                    w_min = float(weight.min())
                    w_max = float(weight.max())
                    if w_min == 0.0 and w_max == 0.0:
                        if not reuse_outputs and g.warmth and wf is None:
                            wf = np.zeros(shape, np.float32)
                        continue
                if g.edge_aware and not (w_min == 1.0 and w_max == 1.0 and edge_ones_exact):
                    if precomputed is None:
                        precomputed = _prepare_guided_mask_guide(
                            guide_l, scratch=scratch,
                            mean_out=scratch.get("gmg_mi", shape, np.float32) if scratch is not None else None,
                            denom_out=scratch.get("gmg_dn", shape, np.float32) if scratch is not None else None,
                        )
                    weight = _guided_filter_mask(
                        weight, guide_l, scratch=scratch, precomputed_guide=precomputed, out=weight,
                    )
        if g.exposure_ev:
            np.multiply(weight, np.float32(g.exposure_ev), out=acc_tmp)
            ev += acc_tmp
        if g.highlights:
            np.multiply(weight, np.float32(g.highlights), out=acc_tmp)
            hl += acc_tmp
        if g.shadows:
            np.multiply(weight, np.float32(g.shadows), out=acc_tmp)
            sh += acc_tmp
        if g.warmth:
            if wf is None:
                if reuse_outputs and scratch is not None:
                    wf = scratch.get("lmf_wf", shape, np.float32)
                    wf.fill(np.float32(0.0))
                else:
                    wf = np.zeros(shape, np.float32)
            np.multiply(weight, np.float32(g.warmth), out=acc_tmp)
            wf += acc_tmp
    np.clip(hl, -1, 1, out=hl)
    np.clip(sh, -1, 1, out=sh)
    if wf is not None:
        np.clip(wf, -1.5, 1.5, out=wf)
    return (ev, hl, sh), wf


def tone_fields(gradients,geometry,highlights,shadows,grid=None,guide_l=None):
    grid=geometry.source_grid() if grid is None else grid
    shape=(geometry.target_size[1],geometry.target_size[0])
    ev=np.zeros(shape,np.float32)
    hl=np.full(shape,highlights,np.float32); sh=np.full(shape,shadows,np.float32)
    for g in gradients:
        if g.active:
            weight=effective_mask_weight(g,geometry,grid,guide_l=guide_l)
            ev+=weight*np.float32(g.exposure_ev)
            hl+=weight*np.float32(g.highlights)
            sh+=weight*np.float32(g.shadows)
    np.clip(hl,-1,1,out=hl); np.clip(sh,-1,1,out=sh)
    return ev,hl,sh


def warmth_field(gradients,geometry,grid=None,guide_l=None):
    if not any(g.active and g.warmth for g in gradients):
        return None
    grid=geometry.source_grid() if grid is None else grid
    shape=(geometry.target_size[1],geometry.target_size[0])
    wf=np.zeros(shape,np.float32)
    for g in gradients:
        if g.active and g.warmth:
            wf+=effective_mask_weight(g,geometry,grid,guide_l=guide_l)*np.float32(g.warmth)
    np.clip(wf,-1.5,1.5,out=wf)
    return wf


CLIPPING_OVERLAY_MODES = ("combined", "rgb")
COMBINED_CLIPPING_HIGH_RGBA = (255, 70, 70, 170)
COMBINED_CLIPPING_BLACK_RGBA = (65, 115, 255, 170)
CHANNEL_CLIPPING_BLACK_RGBA = (76, 68, 248, 190)
# Index bitmask: (R == 255) << 2 | (G == 255) << 1 | (B == 255).
# Bitmask 7 (all 255) uses dark charcoal-slate so pure-white blowout contrasts cleanly.
CHANNEL_CLIPPING_HIGHLIGHT_LUT = np.array(
    [
        (0, 0, 0, 0),        # 0: none
        (56, 176, 255, 185),  # 1: B
        (56, 224, 104, 185),  # 2: G
        (54, 228, 234, 190),  # 3: G + B (cyan)
        (255, 68, 68, 185),   # 4: R
        (242, 82, 232, 190),  # 5: R + B (magenta)
        (255, 206, 44, 190),  # 6: R + G (yellow)
        (48, 48, 56, 205),    # 7: R + G + B (neutral ceiling)
    ],
    dtype=np.uint8,
)
CHANNEL_CLIPPING_HIGHLIGHT_LUT.setflags(write=False)


def clipping_overlay_rgba(
    pixels: np.ndarray,
    *,
    mode: str = "combined",
    check_budget: bool = False,
) -> np.ndarray:
    """Compute a read-only RGBA SDR clipping overlay from an H x W x 3 uint8 image."""
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or pixels.dtype != np.uint8
        or pixels.shape[0] < 1
        or pixels.shape[1] < 1
    ):
        raise ValueError("Clipping overlay input must be a non-empty H x W x 3 uint8 RGB array.")
    if mode not in CLIPPING_OVERLAY_MODES:
        raise ValueError(f"Unsupported clipping overlay mode: {mode!r}")
    if check_budget and pixels.nbytes * 7 / 3 + 1600 * 1600 * 3 > 64 * 1024 ** 2:
        raise MemoryError("Overlay exceeds display memory budget; zoom in or resize the window.")
    h, w = pixels.shape[:2]
    result = np.zeros((h, w, 4), np.uint8)
    for top in range(0, h, 128):
        bottom = min(h, top + 128)
        block = result[top:bottom]
        image = pixels[top:bottom]
        if mode == "combined":
            block[np.any(image == 255, axis=2)] = COMBINED_CLIPPING_HIGH_RGBA
            block[np.all(image == 0, axis=2)] = COMBINED_CLIPPING_BLACK_RGBA
        else:
            r, g, b = image[..., 0], image[..., 1], image[..., 2]
            code = (
                ((r == 255).astype(np.uint8) << 2)
                | ((g == 255).astype(np.uint8) << 1)
                | (b == 255).astype(np.uint8)
            )
            block[:] = CHANNEL_CLIPPING_HIGHLIGHT_LUT[code]
            block[(r | g | b) == 0] = CHANNEL_CLIPPING_BLACK_RGBA
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class OverlaySpec:
    mode: str
    gradient: LinearGradient | None = None
    channel_mode: str = "combined"


def overlay_pixels(
    pixels,
    geometry,
    spec,
    *,
    guide_provider=None,
    cancel=None,
    pad_full_rect: bool = False,
):
    """One bounded display-only RGBA overlay; never part of image processing."""
    if spec is None:
        return None
    if spec.mode == "clipping":
        return clipping_overlay_rgba(pixels, mode=spec.channel_mode, check_budget=True)
    if pixels.nbytes*7/3+1600*1600*3>64*1024**2:
        raise MemoryError("Overlay exceeds display memory budget; zoom in or resize the window.")
    h,w=pixels.shape[:2]
    result=np.zeros((h,w,4),np.uint8)
    uses_guide = bool(spec.mode == "mask" and spec.gradient and spec.gradient.uses_image_guide)
    edge_halo = MASK_EDGE_HALO_PX if (uses_guide and spec.gradient.edge_aware) else 0
    exact_full_pad = False
    full_w = full_h = l_i = t_i = r_i = b_i = 0
    if pad_full_rect and uses_guide and guide_provider is not None and edge_halo > 0:
        full_w, full_h = output_size(geometry.source_size, geometry.composition)
        l, t, r, b = geometry.rect
        l_i, t_i, r_i, b_i = round(l), round(t), round(r), round(b)
        exact_full_pad = (
            abs(l - l_i) <= 1e-6
            and abs(t - t_i) <= 1e-6
            and abs(r - r_i) <= 1e-6
            and abs(b - b_i) <= 1e-6
            and (r_i - l_i, b_i - t_i) == (w, h)
        )
    for top in range(0,h,128):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        bottom=min(h,top+128); block=result[top:bottom]
        if spec.mode=="mask" and spec.gradient:
            if uses_guide:
                if exact_full_pad:
                    pl = max(0, l_i - edge_halo)
                    pr = min(full_w, r_i + edge_halo)
                    pt = max(0, t_i + top - edge_halo)
                    pb = min(full_h, t_i + bottom + edge_halo)
                    p_geom = RenderGeometry(
                        geometry.source_size,
                        geometry.composition,
                        (pl, pt, pr, pb),
                        (pr - pl, pb - pt),
                        geometry.distortion,
                    )
                    p_grid = p_geom.source_grid()
                    guide_strip = guide_provider(top, bottom, p_geom, p_grid)
                    padded_w = effective_mask_weight(spec.gradient, p_geom, grid=p_grid, guide_l=guide_strip)
                    weight = padded_w[t_i + top - pt : t_i + bottom - pt, l_i - pl : l_i - pl + w]
                else:
                    p_top = max(0, top - edge_halo)
                    p_bottom = min(h, bottom + edge_halo)
                    p_geom = geometry.rows(p_top, p_bottom)
                    if guide_provider is not None:
                        p_grid = p_geom.source_grid()
                        guide_strip = guide_provider(p_top, p_bottom, p_geom, p_grid)
                        padded_w = effective_mask_weight(spec.gradient, p_geom, grid=p_grid, guide_l=guide_strip)
                    else:
                        rgb_strip = pixels[p_top:p_bottom].astype(np.float32) / np.float32(255.0)
                        guide_strip = (
                            np.float32(0.2126) * rgb_strip[..., 0]
                            + np.float32(0.7152) * rgb_strip[..., 1]
                            + np.float32(0.0722) * rgb_strip[..., 2]
                        ).astype(np.float32, copy=False)
                        padded_w = effective_mask_weight(spec.gradient, p_geom, guide_l=guide_strip)
                    weight = padded_w[top - p_top : top - p_top + (bottom - top)]
            else:
                weight=gradient_weight(spec.gradient,geometry.rows(top,bottom))
            block[...,:3]=(70,205,210)
            block[...,3]=np.rint(weight*90).astype(np.uint8)
    result.setflags(write=False)
    return result
