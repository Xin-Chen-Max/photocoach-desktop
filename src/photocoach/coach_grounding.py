"""Pure-NumPy tonal, clipping, shadow-crush, curve, and color-balance grounding helpers.

Leaf evidence module with zero imports from PySide6, histogram, gradients,
composition, coach_mask_grounding, coach_scoring, coach_agent, agent_runtime,
or telemetry.
"""
from __future__ import annotations

import math
import re
from typing import Any
import unicodedata

import numpy as np

from .color_grading import ColorGrading, WHEEL_NAMES, _wheel_delta
from .imaging import RawOptions
from .state import validate_curve


REGIONS = ("whole", "top_left", "top_center", "top_right", "middle_left",
           "center", "middle_right", "bottom_left", "bottom_center", "bottom_right")
NEAR_WHITE_THRESHOLD = 250
NEAR_BLACK_THRESHOLD = 5
_CLIP_KIND_THRESHOLD = 0.005
_NEAR_BLACK_CRUSH_THRESHOLD = 0.04
HIGHLIGHT_CLIP_KINDS = ("none", "single_channel", "dual_channel", "neutral_blowout")
SHADOW_CRUSH_KINDS = (
    "none",
    "single_channel_shadow",
    "dual_channel_shadow",
    "near_black_crush",
    "blocked_blacks",
)
SHADOW_CHROMATIC_TONES = (
    "neutral",
    "warm_split_tone",
    "cool_blue_hour",
    "deep_green",
    "chromatic",
)
CURVE_WASHED_BLACK_THRESHOLD = 0.08
CURVE_MATTE_MAX_BLACK_Y = 0.22
CURVE_SHADOW_CRUSH_X_THRESHOLD = 0.08
CURVE_MIDTONE_SLOPE_THRESHOLD = 2.0
CURVE_MAX_SLOPE_THRESHOLD = 2.6
CURVE_EFFECTIVE_SLOPE_THRESHOLD = 2.35
CURVE_STATUS_KINDS = (
    "identity",
    "clean",
    "matte_film_intent",
    "washed_black",
    "crushed_shadows",
    "steep_midtone_slope",
    "non_monotonic",
)
CURVE_ISSUE_KINDS = (
    "non_monotonic",
    "washed_black",
    "crushed_shadows",
    "steep_midtone_slope",
)
COLOR_BALANCE_KINDS = (
    "neutral",
    "split_tone_clean",
    "creative_grade_intent",
    "neutral_gray_shift",
    "midtone_cast",
    "skin_tone_shift",
    "wb_grading_conflict",
)
COLOR_CAST_DIRECTIONS = (
    "neutral",
    "warm_amber",
    "yellow_cast",
    "green_cast",
    "teal_cyan",
    "cool_blue",
    "magenta_cast",
    "red_cast",
)
COLOR_BALANCE_ISSUE_KINDS = (
    "neutral_gray_shift",
    "midtone_cast",
    "skin_tone_shift",
    "wb_grading_conflict",
    "roi_neutral_gray_shift",
    "roi_skin_tone_shift",
)
NEUTRAL_ANCHOR_CHROMA_MAX = 8.0
NEUTRAL_SHIFT_WARN_AB = 4.5
NEUTRAL_SHIFT_CREATIVE_MAX_AB = 14.0
MIDTONE_GREEN_MAGENTA_WARN_A = 3.5
MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A = 7.5
MIDTONE_CAST_WARN_AB = 5.5
SKIN_SHIFT_GREEN_MAGENTA_WARN_A = 3.0
SKIN_SHIFT_WARN_AB = 4.8
ROI_NEUTRAL_SHIFT_WARN_AB = 4.5
ROI_SKIN_SHIFT_WARN_AB = 4.2
_CURVE_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?\n—–，。；：！？、]|\b(?:but|however|yet|though|although|while)\b|但是|不过|但|而是|反而|却"
)
_CURVE_NEGATION_PREFIX_RE = re.compile(
    r"(?:\bnon-(?:faded?|matte|washed|lifted)\b|"
    r"\b(?:not|no|never|without|avoid(?:ing)?|dislike|hate|stop|"
    r"don't|dont|doesn't|doesnt|didn't|didnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|wouldn't|wouldnt|couldn't|couldnt|"
    r"shouldn't|shouldnt|won't|wont|cannot|can't|cant|less|prevent(?:ing)?|"
    r"instead\s+of|rather\s+than|already\s+has|already\s+looks?|"
    r"too|unwanted|accidental|"
    r"check(?:ing)?|inspect(?:ing)?|diagnos(?:e|ing)?|audit(?:ing)?|evaluat(?:e|ing)?|"
    r"measur(?:e|ing)?|why\b)\b|"
    r"(?:fix(?:ing)?|remov(?:e|ing)|eliminat(?:e|ing)|clear(?:ing)?|reduc(?:e|ing)|undo(?:ing)?)"
    r"(?:\s+(?!and\b|or\b|then\b|with\b)[a-z'-]+){0,3}\s*$|"
    r"(?:改善|修复|消除|去除|去掉|减弱|拉回|解决)[^\n，。；、与和并而]{0,8}$|"
    r"不要太|别太|不要|别做|别|不能|不可|不想|不用|无需|不必|不是|而非|而不是|莫|勿|避免|防止|切忌|切勿|拒绝|并非|没必要|"
    r"不想要|不喜欢|不需要|不太|不希望|已经有|本来就|太重|过于|"
    r"检查|查看|诊断|评估|检测|为什么|为何)"
)
_CURVE_NEGATION_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:look|style|effect|tone|render(?:ing)?|result|blacks?)\s+)?(?:"
    r"is\s+(?:not|what\s+(?:i|we)\s+(?:want|need)\s+to\s+avoid|unwanted|undesired|too\s+strong)|"
    r"are\s+(?:not|unwanted|undesired|too\s+strong)|isn't|aren't|"
    r"(?:not|never)\s+(?:desired|wanted|needed|requested)|"
    r"should\s+be\s+(?:avoided|removed|fixed)|"
    r"就不用(?:了)?|不用(?:了)?|不需要(?:了)?|不想要|不喜欢|没必要|不可取|太重|不好看|算了"
    r")"
)
_FADED_MATTE_GOAL_RE = re.compile(
    r"\b(?:faded\s+(?:film|matte|blacks?|look|shadows?|effect|tones?)|"
    r"fade\s+(?:film|matte|look|effect|blacks?|shadows?)|"
    r"matte\s+(?:film|blacks?|look|shadows?|finish|tones?)|"
    r"lifted\s+blacks?|milky\s+blacks?|vintage\s+film|retro\s+film|analog\s+fade|film\s+fade|"
    r"washed[\s-]+(?:film|matte|vintage))\b|"
    r"胶片(?:雾感|灰雾|褪色|感)|复古胶片|雾感黑位|灰雾(?:黑位|阴影)?|哑光胶片|发灰胶片|淡雅胶片|褪色(?:胶片|黑位|阴影)|提亮黑点|柔和雾感"
)
_MOODY_SHADOW_GOAL_RE = re.compile(
    r"\b(?:low[\s-]+key|(?:dramatic|low[\s-]+key|keep(?:\s+the)?)\s+(?:dark\s+)?silhouett\w*|film\s+noir|chiaroscuro|"
    r"(?:deep|rich|moody|dramatic|dark)\s+(?:moody\s+)?(?:blue[\s-]*hour|split[\s-]*ton\w*|shadows?)|"
    r"blue[\s-]*hour(?:\s+shadows?)?|"
    r"warm\s+split[\s-]*ton\w*|split[\s-]*ton(?:e|ed)\s+shadows?)\b|"
    r"低调|深邃(?:阴影|暗部)|暗调氛围|蓝调(?:时刻|暗部|阴影)|暖调(?:暗部|阴影)|分离色调|冷暖分离|黑色电影|浓郁暗部|(?:低调|深邃|暗调|保留)[^\n，。；、]{0,4}剪影",
    re.I,
)
_SHADOW_PROTECT_EXPLICIT_RE = re.compile(
    r"\b(?:(?:preserve|protect|keep)\s+(?:the\s+|dark\s+|deep\s+)?shadows?\s+(?:detail|texture|separation)|"
    r"(?:preserve|protect|keep)\s+(?:the\s+)?shadows?\s*(?:,|and|without|$)|"
    r"(?:without|don't|dont|do\s+not|avoid(?:ing)?|no|never)\s+(?:crushing|blocking|losing|clipping)\s+(?:the\s+|dark\s+)?(?:blacks?|shadows?)|"
    r"(?:no|without|avoid(?:ing)?)\s+(?:blocked|crushed)\s+(?:the\s+|dark\s+|deep\s+)?(?:blacks?|shadows?))\b|"
    r"不要死黑|别死黑|避免死黑|防止死黑|不压死|别压死|保留暗部(?:细节|纹理|层次)|保护暗部|保留阴影(?:细节|纹理)",
    re.I,
)
_SHADOW_LIFT_ACTION_RE = re.compile(
    r"\b(?:(?:recover|lift(?:ing)?|open(?:ing)?(?:\s+up)?|brighten(?:ing)?)\s+(?:the\s+|dark\s+|deep\s+)?shadows?\b|"
    r"(?:lift(?:ing)?|brighten(?:ing)?|open(?:ing)?(?:\s+up)?|recover(?:ing)?)\s+(?:the\s+)?(?:dark\s+|foreground\s+){0,2}silhouett\w*)|"
    r"提亮暗部|提亮阴影|拉回暗部|恢复暗部|提亮[^\n，。；、]{0,8}剪影",
    re.I,
)
_SHADOW_LIFT_NEGATION_RE = re.compile(
    r"\b(?:don't|dont|do\s+not|never|without|avoid(?:ing)?|no|not)\b|不要|别|不用|无需|不必|没必要",
    re.I,
)
_COLOR_PROTECT_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?\n—–，。；：！？、]|\b(?:but|however|yet|though|although|while|and|then)\b|(?=\b(?:without|avoid(?:ing)?)\b)|但是|不过|但|而是|反而|却|并且|并|而且|以及"
)
_COLOR_NEGATION_PREFIX_RE = re.compile(
    r"(?:\bnon-(?:faded?|matte|washed|lifted)\b|"
    r"\b(?:not|no|never|without|avoid(?:ing)?|dislike|hate|stop|"
    r"don't|dont|doesn't|doesnt|didn't|didnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|wouldn't|wouldnt|couldn't|couldnt|"
    r"shouldn't|shouldnt|won't|wont|cannot|can't|cant|less|prevent(?:ing)?|"
    r"instead\s+of|rather\s+than|already\s+has|already\s+looks?|"
    r"too|unwanted|accidental|"
    r"check(?:ing)?|inspect(?:ing)?|diagnos(?:e|ing)?|audit(?:ing)?|evaluat(?:e|ing)?|"
    r"measur(?:e|ing)?|why\b)\b|"
    r"(?:fix(?:ing)?|remov(?:e|ing)|eliminat(?:e|ing)|clear(?:ing)?|reduc(?:e|ing)|undo(?:ing)?|"
    r"neutraliz(?:e|ing)|correct(?:ing|s)?|balanc(?:e|ing)\s+out|counteract(?:ing)?|strip(?:ping)?|ton(?:e|ing)\s+down)"
    r"(?:\s+(?!and\b|or\b|then\b|with\b)[a-z'-]+){0,4}\s*$|"
    r"(?:改善|修复|消除|去除|去掉|减弱|拉回|解决|中和|校正|抵消)[^\n，。；、与和并而]{0,8}$|"
    r"不要太|别太|不要|别做|别|不能|不可|不想|不用|无需|不必|不是|而非|而不是|莫|勿|避免|防止|切忌|切勿|拒绝|并非|没必要|"
    r"不想要|不喜欢|不需要|不太|不希望|已经有|本来就|太重|过于|"
    r"检查|查看|诊断|评估|检测|为什么|为何)"
)
_COLOR_NEGATION_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:look|style|effect|tone|grade|grading|cast|tint|shift|render(?:ing)?|result|colors?)\s+)?(?:"
    r"(?:is|looks?|feels?|seems?)\s+(?:not|what\s+(?:i|we)\s+(?:want|need)\s+to\s+avoid|unwanted|undesired|too\s+strong|too\s+heavy|too\s+intense|too\s+saturated)|"
    r"(?:are|look|feel|seem)\s+(?:not|unwanted|undesired|too\s+strong|too\s+heavy|too\s+intense|too\s+saturated)|"
    r"too\s+(?:strong|heavy|intense|saturated|harsh|much)|"
    r"isn't|aren't|"
    r"(?:not|never)\s+(?:desired|wanted|needed|requested)|"
    r"should\s+be\s+(?:avoided|removed|fixed)|"
    r"就不用(?:了)?|不用(?:了)?|不需要(?:了)?|不想要|不喜欢|没必要|不可取|太重|不好看|算了"
    r")"
)
_CREATIVE_COLOR_GRADE_GOAL_RE = re.compile(
    r"\b(?:teal[\s-]+(?:and|&|/)[\s-]+orange|teal[\s-]+orange|orange[\s-]+(?:and|&|/)[\s-]+teal|"
    r"split[\s-]*ton\w*|color[\s-]+grad(?:e|ing)|"
    r"cinematic\s+(?:grad\w*|colou?r\w*|look|tones?|mood)(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"warm\s+(?:golden|vintage|film|sunset|cinematic|amber)(?:\s+(?:look|tone|tones|grade|grading))?(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"golden[\s-]+(?:hour|warmth|film|grade|tones?)(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"cool\s+(?:twilight|blue[\s-]*hour|cyan|teal|cinematic|moody|film)(?:\s+(?:look|tone|tones|grade|grading))?(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"blue[\s-]*hour(?:\s+(?:grade|look|tones?))?(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"cyberpunk|cross[\s-]*process\w*|vintage\s+film|retro\s+film|stylized\s+colou?r\w*|"
    r"creative\s+(?:tint|cast|grad(?:e|ing)|colou?r)|sepia|duotone|"
    r"warm\s+highlights(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b)|"
    r"cool\s+shadows(?!\s*(?:colou?r\s+)?(?:cast|tint|shift|bleed)\b))\b|"
    r"青橙(?:调|色调|调色)?(?!色?偏)|冷暖分离|分离色调|电影(?:感)?(?:调色|色调|色彩)|暖调胶片|复古暖色|"
    r"金色(?:暖调|电影|氛围)|冷调(?:氛围|蓝调|青色|调色)(?!色?偏)|蓝调(?:时刻|氛围|色调)(?!色?偏)|"
    r"赛博朋克|风格化调色|创意(?:调色|色调)|胶片(?:暖调|冷调|调色)|青色阴影|暖色高光|冷色暗部",
    re.I,
)
_SKIN_TONE_PROTECT_GOAL_RE = re.compile(
    r"\b(?:(?:preserve|protect|keep|maintain)\s+(?:the\s+)?skin(?:\s+(?:tones?|complexion))?(?=\s+(?:natural|clean|accurate|healthy|unshifted|untinted|looking)\b|\s*(?:,|$))|"
    r"(?:preserve|protect|keep|maintain|natural|clean|accurate|healthy|true|flattering)\s+(?:the\s+)?skin[\s-]*(?:tones?|complexion)|"
    r"(?:natural|healthy|accurate|flattering)\s+skin\b|"
    r"skin(?:[\s-]*(?:tones?|complexion))?\s+(?:natural|clean|intact|protected|accurate|healthy|unshifted|untinted)|"
    r"(?:without|avoid(?:ing)?|no|don't|dont|do\s+not|never)\s+(?:shifting|tinting|contaminating|cooling|greening|magenta)\s+(?:the\s+)?skin(?:[\s-]*(?:tones?|complexion))?|"
    r"portrait\s+skin[\s-]*tones?)\b|"
    r"(?:保留|保护|保持|维持|还原)(?:自然|健康|真实)?肤色|肤色(?:自然|准确|干净|不偏色|不要偏|别偏)|不要(?:染偏|带偏|破坏)肤色",
    re.I,
)
_NEUTRAL_BALANCE_PROTECT_GOAL_RE = re.compile(
    r"\b(?:(?:keep|preserve|protect)\s+(?:the\s+)?(?:whites?|grays?|greys?|neutrals?|midtones?)\s+(?:clean|neutral|pure|accurate|unshifted|untinted)|"
    r"(?:clean|accurate|true|natural|neutral)\s+(?:white\s+balance|grays?|greys?|neutrals?|colou?r\s+balance)|"
    r"(?:no|without|avoid(?:ing)?|(?:don't|do\s+not|dont|never)(?:\s+want)?)\s+(?:(?:an?\s+|any\s+|the\s+)?)?(?:(?:colou?r|green|magenta|warm|cool|cyan|teal|yellow|amber|blue|orange)\s+)*(?:colou?r\s+)?(?:cast|tint|shift|bleed)|"
    r"(?:fix|remove|correct|neutralize|eliminate)\s+(?:(?:the|an?|any|this|excess)\s+)?(?:(?:warm|cool|green|magenta|yellow|cyan|teal|amber|blue|orange|sunset|twilight|shadow|midtone|highlight)\s+)*(?:colou?r\s+)?(?:cast|tint|shift))\b|"
    r"保持(?:中性|白平衡|白色纯净|灰阶中性)|(?:准确|纯净|自然|中性)(?:白平衡|色彩平衡|中性灰)|"
    r"(?:不要|别|避免|防止|无)(?:偏色|色偏|发绿|偏绿|偏洋红|染偏)|"
    r"(?:去除|消除|校正|修正|改善|中和)(?:色偏|偏色|发绿|偏暖|偏冷)",
    re.I,
)


def _pixels(pixels):
    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3
            or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1 or max(pixels.shape[:2]) > 768):
        raise ValueError("Evidence requires a bounded RGB SDR preview.")
    return pixels


def _region(pixels, name):
    if name == "whole":
        return pixels
    index = REGIONS.index(name) - 1
    y, x = divmod(index, 3)
    h, w = pixels.shape[:2]
    return pixels[min(h-1, y*h//3):max(min(h, (y+1)*h//3), min(h-1, y*h//3)+1),
                  min(w-1, x*w//3):max(min(w, (x+1)*w//3), min(w-1, x*w//3)+1)]


def _roi_pixel_bounds(shape: tuple[int, ...], roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Map normalized [left, top, right, bottom] ROI into non-empty integer pixel slice bounds."""
    h, w = int(shape[0]), int(shape[1])
    left, top, right, bottom = roi
    x0 = max(0, min(w - 1, int(math.floor(left * w))))
    y0 = max(0, min(h - 1, int(math.floor(top * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(right * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(bottom * h))))
    return x0, y0, x1, y1


def _classify_highlight_clipping(
    display_ceiling: float,
    all_channels_ceiling: float,
    dual_channel_ceiling: float,
    single_channel_ceiling: float,
) -> str:
    if display_ceiling < _CLIP_KIND_THRESHOLD:
        return "none"
    if all_channels_ceiling >= _CLIP_KIND_THRESHOLD:
        return "neutral_blowout"
    if dual_channel_ceiling >= _CLIP_KIND_THRESHOLD:
        return "dual_channel"
    if single_channel_ceiling >= _CLIP_KIND_THRESHOLD:
        return "single_channel"
    # Mixed sub-threshold hits that sum past _CLIP_KIND_THRESHOLD: break ties toward higher severity.
    if all_channels_ceiling >= dual_channel_ceiling and all_channels_ceiling >= single_channel_ceiling:
        return "neutral_blowout"
    if dual_channel_ceiling >= single_channel_ceiling:
        return "dual_channel"
    return "single_channel"


def _classify_shadow_crush(
    all_channels_floor: float,
    all_channels_near_floor: float,
    any_channel_floor: float,
    dual_channel_floor: float,
    single_channel_floor: float,
) -> str:
    if all_channels_floor >= _CLIP_KIND_THRESHOLD:
        return "blocked_blacks"
    if all_channels_near_floor >= _NEAR_BLACK_CRUSH_THRESHOLD:
        return "near_black_crush"
    if any_channel_floor < _CLIP_KIND_THRESHOLD:
        return "none"
    if dual_channel_floor >= _CLIP_KIND_THRESHOLD:
        return "dual_channel_shadow"
    if single_channel_floor >= _CLIP_KIND_THRESHOLD:
        return "single_channel_shadow"
    if all_channels_floor >= dual_channel_floor and all_channels_floor >= single_channel_floor:
        return "blocked_blacks"
    if dual_channel_floor >= single_channel_floor:
        return "dual_channel_shadow"
    return "single_channel_shadow"


def _classify_shadow_chromatic_tone(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    chromatic_mask: np.ndarray,
    shadow_crush_kind: str,
) -> str:
    if shadow_crush_kind not in ("single_channel_shadow", "dual_channel_shadow"):
        return "neutral"
    if not bool(np.any(chromatic_mask)):
        return "neutral"
    mr = float(r[chromatic_mask].mean())
    mg = float(g[chromatic_mask].mean())
    mb = float(b[chromatic_mask].mean())
    if mr - mb >= 8.0 and mr >= mg * 0.85:
        return "warm_split_tone"
    if mb - mr >= 8.0 and mb >= mg * 0.85:
        return "cool_blue_hour"
    if mg - max(mr, mb) >= 8.0:
        return "deep_green"
    if max(mr, mg, mb) - min(mr, mg, mb) >= 8.0:
        return "chromatic"
    return "neutral"


def measure_shadow_crush(pixels: np.ndarray) -> dict[str, Any]:
    """Pure-NumPy per-channel shadow floor (=0) vs near-black (<=5) crush stats for HxWx3 uint8 RGB."""
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
    ):
        raise ValueError("Shadow crush inspection requires a non-empty H x W x 3 uint8 RGB array.")

    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    count = int(pixels.shape[0] * pixels.shape[1])
    lo_r = r == 0
    lo_g = g == 0
    lo_b = b == 0
    lo_count = lo_r.astype(np.uint8) + lo_g.astype(np.uint8) + lo_b.astype(np.uint8)

    nb_r = r <= NEAR_BLACK_THRESHOLD
    nb_g = g <= NEAR_BLACK_THRESHOLD
    nb_b = b <= NEAR_BLACK_THRESHOLD
    nb_count = nb_r.astype(np.uint8) + nb_g.astype(np.uint8) + nb_b.astype(np.uint8)

    all_black_cnt = int(np.count_nonzero(lo_count == 3))
    dual_black_cnt = int(np.count_nonzero(lo_count == 2))
    single_black_cnt = int(np.count_nonzero(lo_count == 1))
    any_black_cnt = int(np.count_nonzero(lo_count >= 1))
    all_near_cnt = int(np.count_nonzero(nb_count == 3))
    near_only_cnt = int(np.count_nonzero((nb_count == 3) & (lo_count < 3)))
    any_near_cnt = int(np.count_nonzero(nb_count >= 1))

    all_channels_floor = float(all_black_cnt / count)
    dual_channel_floor = float(dual_black_cnt / count)
    single_channel_floor = float(single_black_cnt / count)
    any_channel_floor = float(any_black_cnt / count)
    all_channels_near_floor = float(all_near_cnt / count)
    near_black_only = float(near_only_cnt / count)
    any_channel_near_floor = float(any_near_cnt / count)

    per_channel: dict[str, dict[str, float]] = {}
    raw_counts: dict[str, dict[str, int]] = {}
    for name, lo_mask, nb_mask in (("r", lo_r, nb_r), ("g", lo_g, nb_g), ("b", lo_b, nb_b)):
        floor_c = int(np.count_nonzero(lo_mask))
        near_floor_c = int(np.count_nonzero(nb_mask))
        raw_counts[name] = {"floor": floor_c, "near_floor": near_floor_c}
        per_channel[name] = {
            "floor_fraction": float(floor_c / count),
            "near_floor_fraction": float(near_floor_c / count),
        }

    crush_kind = _classify_shadow_crush(
        all_channels_floor,
        all_channels_near_floor,
        any_channel_floor,
        dual_channel_floor,
        single_channel_floor,
    )
    chromatic_mask = ((lo_count == 1) | (lo_count == 2)) & (nb_count < 3)
    chromatic_tone = _classify_shadow_chromatic_tone(r, g, b, chromatic_mask, crush_kind)

    if crush_kind == "blocked_blacks":
        crushed_channels = [c for c in ("r", "g", "b") if per_channel[c]["floor_fraction"] >= _CLIP_KIND_THRESHOLD]
        if len(crushed_channels) < 3:
            crushed_channels = [c for c in ("r", "g", "b") if per_channel[c]["floor_fraction"] > 0.0]
    elif crush_kind == "near_black_crush":
        crushed_channels = [
            c for c in ("r", "g", "b") if per_channel[c]["near_floor_fraction"] >= _NEAR_BLACK_CRUSH_THRESHOLD
        ]
        if len(crushed_channels) < 3:
            crushed_channels = [c for c in ("r", "g", "b") if per_channel[c]["near_floor_fraction"] > 0.0]
    elif crush_kind in ("single_channel_shadow", "dual_channel_shadow"):
        crushed_channels = [c for c in ("r", "g", "b") if per_channel[c]["floor_fraction"] >= _CLIP_KIND_THRESHOLD]
        if not crushed_channels:
            crushed_channels = [c for c in ("r", "g", "b") if per_channel[c]["floor_fraction"] > 0.0]
    else:
        crushed_channels = []
    surviving_shadow_channels = [c for c in ("r", "g", "b") if c not in crushed_channels]

    return {
        **per_channel,
        "pixels": count,
        "display_floor_fraction": all_channels_floor,
        "all_channels_floor_fraction": all_channels_floor,
        "dual_channel_floor_fraction": dual_channel_floor,
        "single_channel_floor_fraction": single_channel_floor,
        "any_channel_floor_fraction": any_channel_floor,
        "all_channels_near_floor_fraction": all_channels_near_floor,
        "near_black_only_fraction": near_black_only,
        "any_channel_near_floor_fraction": any_channel_near_floor,
        "shadow_crush_kind": crush_kind,
        "shadow_chromatic_tone": chromatic_tone,
        "crushed_shadow_channels": crushed_channels,
        "surviving_shadow_channels": surviving_shadow_channels,
        "_counts": {
            "total": count,
            "all_black": all_black_cnt,
            "dual_black": dual_black_cnt,
            "single_black": single_black_cnt,
            "any_black": any_black_cnt,
            "all_near_black": all_near_cnt,
            "near_black_only": near_only_cnt,
            "any_near_black": any_near_cnt,
            "channels": raw_counts,
        },
    }


def shadow_crush_telemetry(pixels: np.ndarray, *, round_digits: int | None = 2) -> dict[str, Any]:
    """Return histogram_from_pixels-aligned shadow floor and near-black percentages without PySide6."""
    stats = measure_shadow_crush(pixels)
    counts = stats["_counts"]
    total = counts["total"]

    def _pct(cnt: int) -> float:
        val = float(cnt * 100 / total)
        return round(val, round_digits) if round_digits is not None else val

    ch_counts = counts["channels"]
    return {
        "black_percent": _pct(counts["all_black"]),
        "any_channel_black_percent": _pct(counts["any_black"]),
        "single_channel_black_percent": _pct(counts["single_black"]),
        "dual_channel_black_percent": _pct(counts["dual_black"]),
        "all_near_black_percent": _pct(counts["all_near_black"]),
        "channel_black_percent": {c: _pct(ch_counts[c]["floor"]) for c in ("r", "g", "b")},
        "channel_near_black_percent": {c: _pct(ch_counts[c]["near_floor"]) for c in ("r", "g", "b")},
        "shadow_crush_kind": stats["shadow_crush_kind"],
        "shadow_chromatic_tone": stats["shadow_chromatic_tone"],
        "crushed_shadow_channels": list(stats["crushed_shadow_channels"]),
        "surviving_shadow_channels": list(stats["surviving_shadow_channels"]),
    }


def measure_channel_clipping(pixels: np.ndarray) -> dict[str, Any]:
    """Pure-NumPy per-channel vs all-channel SDR ceiling/floor statistics for any HxWx3 uint8 array."""
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
    ):
        raise ValueError("Channel clipping inspection requires a non-empty H x W x 3 uint8 RGB array.")
    shadow = measure_shadow_crush(pixels)

    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    count = int(pixels.shape[0] * pixels.shape[1])
    hi_r = r == 255
    hi_g = g == 255
    hi_b = b == 255
    hi_count = hi_r.astype(np.uint8) + hi_g.astype(np.uint8) + hi_b.astype(np.uint8)

    white_cnt = int(np.count_nonzero(hi_count >= 1))
    all_white_cnt = int(np.count_nonzero(hi_count == 3))
    dual_white_cnt = int(np.count_nonzero(hi_count == 2))
    single_white_cnt = int(np.count_nonzero(hi_count == 1))

    display_ceiling = float(white_cnt / count)
    all_channels_ceiling = float(all_white_cnt / count)
    dual_channel_ceiling = float(dual_white_cnt / count)
    single_channel_ceiling = float(single_white_cnt / count)

    per_channel: dict[str, dict[str, Any]] = {}
    raw_counts: dict[str, dict[str, int]] = {}
    sh_counts = shadow["_counts"]["channels"]
    for name, ch, hi_mask in (("r", r, hi_r), ("g", g, hi_g), ("b", b, hi_b)):
        ceil_c = int(np.count_nonzero(hi_mask))
        near_ceil_c = int(np.count_nonzero(ch >= NEAR_WHITE_THRESHOLD))
        floor_c = sh_counts[name]["floor"]
        near_floor_c = sh_counts[name]["near_floor"]
        raw_counts[name] = {
            "ceil": ceil_c,
            "near_ceil": near_ceil_c,
            "floor": floor_c,
            "near_floor": near_floor_c,
        }
        per_channel[name] = {
            "ceiling_fraction": float(ceil_c / count),
            "near_ceiling_fraction": float(near_ceil_c / count),
            "floor_fraction": shadow[name]["floor_fraction"],
            "near_floor_fraction": shadow[name]["near_floor_fraction"],
        }

    clip_kind = _classify_highlight_clipping(
        display_ceiling, all_channels_ceiling, dual_channel_ceiling, single_channel_ceiling
    )
    clipped_channels = [c for c in ("r", "g", "b") if per_channel[c]["ceiling_fraction"] >= _CLIP_KIND_THRESHOLD]
    if (not clipped_channels and clip_kind != "none") or (
        clip_kind == "neutral_blowout" and len(clipped_channels) < 3
    ):
        clipped_channels = [c for c in ("r", "g", "b") if per_channel[c]["ceiling_fraction"] > 0.0]
    surviving_texture_channels = [c for c in ("r", "g", "b") if c not in clipped_channels]

    return {
        **per_channel,
        "pixels": count,
        "display_ceiling_fraction": display_ceiling,
        "all_channels_ceiling_fraction": all_channels_ceiling,
        "dual_channel_ceiling_fraction": dual_channel_ceiling,
        "single_channel_ceiling_fraction": single_channel_ceiling,
        "display_floor_fraction": shadow["display_floor_fraction"],
        "all_channels_floor_fraction": shadow["all_channels_floor_fraction"],
        "dual_channel_floor_fraction": shadow["dual_channel_floor_fraction"],
        "single_channel_floor_fraction": shadow["single_channel_floor_fraction"],
        "any_channel_floor_fraction": shadow["any_channel_floor_fraction"],
        "all_channels_near_floor_fraction": shadow["all_channels_near_floor_fraction"],
        "near_black_only_fraction": shadow["near_black_only_fraction"],
        "any_channel_near_floor_fraction": shadow["any_channel_near_floor_fraction"],
        "highlight_clip_kind": clip_kind,
        "clipped_channels": clipped_channels,
        "surviving_texture_channels": surviving_texture_channels,
        "shadow_crush_kind": shadow["shadow_crush_kind"],
        "shadow_chromatic_tone": shadow["shadow_chromatic_tone"],
        "crushed_shadow_channels": list(shadow["crushed_shadow_channels"]),
        "surviving_shadow_channels": list(shadow["surviving_shadow_channels"]),
        "_counts": {
            "total": count,
            "white": white_cnt,
            "all_white": all_white_cnt,
            "dual_white": dual_white_cnt,
            "single_white": single_white_cnt,
            "black": shadow["_counts"]["all_black"],
            "dual_black": shadow["_counts"]["dual_black"],
            "single_black": shadow["_counts"]["single_black"],
            "any_black": shadow["_counts"]["any_black"],
            "all_near_black": shadow["_counts"]["all_near_black"],
            "any_near_black": shadow["_counts"]["any_near_black"],
            "channels": raw_counts,
        },
    }


def histogram_clipping_telemetry(pixels: np.ndarray, *, round_digits: int | None = 2) -> dict[str, Any]:
    """Return histogram_from_pixels-aligned SDR clipping percentages without importing PySide6."""
    stats = measure_channel_clipping(pixels)
    counts = stats["_counts"]
    total = counts["total"]

    def _pct(cnt: int) -> float:
        val = float(cnt * 100 / total)
        return round(val, round_digits) if round_digits is not None else val

    ch_counts = counts["channels"]
    return {
        "white_percent": _pct(counts["white"]),
        "all_white_percent": _pct(counts["all_white"]),
        "single_channel_white_percent": _pct(counts["single_white"]),
        "dual_channel_white_percent": _pct(counts["dual_white"]),
        "black_percent": _pct(counts["black"]),
        "any_channel_black_percent": _pct(counts["any_black"]),
        "single_channel_black_percent": _pct(counts["single_black"]),
        "dual_channel_black_percent": _pct(counts["dual_black"]),
        "all_near_black_percent": _pct(counts["all_near_black"]),
        "channel_white_percent": {c: _pct(ch_counts[c]["ceil"]) for c in ("r", "g", "b")},
        "channel_near_white_percent": {c: _pct(ch_counts[c]["near_ceil"]) for c in ("r", "g", "b")},
        "channel_black_percent": {c: _pct(ch_counts[c]["floor"]) for c in ("r", "g", "b")},
        "channel_near_black_percent": {c: _pct(ch_counts[c]["near_floor"]) for c in ("r", "g", "b")},
        "highlight_clip_kind": stats["highlight_clip_kind"],
        "clipped_channels": list(stats["clipped_channels"]),
        "surviving_texture_channels": list(stats["surviving_texture_channels"]),
        "shadow_crush_kind": stats["shadow_crush_kind"],
        "shadow_chromatic_tone": stats["shadow_chromatic_tone"],
        "crushed_shadow_channels": list(stats["crushed_shadow_channels"]),
        "surviving_shadow_channels": list(stats["surviving_shadow_channels"]),
    }


def _display_luminance(patch: np.ndarray) -> np.ndarray:
    """Linearize a bounded sRGB patch the same way for grid and exact-box checks."""
    rgb = patch.astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ np.array([.2126, .7152, .0722], dtype=np.float32)


def _encoded_preview_luma(pixels: np.ndarray) -> np.ndarray:
    """Compute unlinearized encoded sRGB BT.709 preview luma matching analyze_scene_lighting."""
    rgb = pixels.astype(np.float32) / 255.0
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _encoded_bimodal_foreground_split(luma_patch: np.ndarray) -> dict[str, Any] | None:
    """Split a dark-median bimodal encoded-luma ROI patch into dark foreground and bright backdrop masks.

    Shared by ``coach_actions._selected_spotlight_override`` and ``coach_agent.evaluate_trial_candidate``
    so spotlight targeting and conflict verification never drift.
    """
    if luma_patch.size < 16:
        return None
    p50, p85 = (float(v) for v in np.percentile(luma_patch, (50, 85)))
    bright_floor = max(0.38, p50 + 0.20)
    # p50 < 0.22 already guarantees at least half of ROI pixels are dark (< 0.22).
    if not (p50 < 0.22 and p85 >= bright_floor):
        return None
    fg_split = min(0.30, max(0.20, p50 + 0.14))
    fg_mask = luma_patch <= fg_split
    bg_mask = luma_patch >= bright_floor
    return {
        "p50": p50,
        "p85": p85,
        "bright_floor": bright_floor,
        "fg_split": fg_split,
        "fg_mask": fg_mask,
        "bg_mask": bg_mask,
        "fg_fraction": float(fg_mask.mean()),
        "bg_fraction": float(bg_mask.mean()),
    }


_CLAUSE_SPLIT_RE = re.compile(r"[.;!?\n。；！？,，]+")
_CURLY_APOS_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
_EN_NEG_WORDS = r"don'?t|do\s+not|never|not|avoid|without|no"
_NEGATION_EN_RE = re.compile(rf"\b(?:{_EN_NEG_WORDS})\b", re.I)
_NEGATION_ZH_RE = re.compile(
    r"(?:不要|别|勿|无需|避免|不希望|不想|而非|而不是|不能|不允许|不是|不\s*$)"
)
_EN_MOD_OPT = r"(?:\s+(?:the|a|an|this|that|my|our|their|main|dark|dim|bright|foreground|front|backlit|underexposed|slightly|intentionally|deliberately|just|only))*"
_EN_SUBJ = r"(?:subjects?|persons?|people|portraits?|figures?|foregrounds?|faces?)"
_EN_BG = r"(?:backgrounds?|backdrops?|sk(?:y|ies))"
_ZH_MOD_OPT = r"(?:一下|一点|一些|些|这个|该|当前|逆光|这种|深邃|明显|干净|纯粹|稍微|略微|适当|的){0,2}"
_ZH_SUBJ = r"(?:人物|主体|人像|前景|脸|面部|人脸)"
_ZH_BG = r"(?:背景|天空)"
_ZH_BRIGHTEN_ONLY_VERBS = r"(?:提亮|调亮|拉亮|增亮)"
_ZH_LIFT_VERBS = r"(?:提亮|调亮|拉亮|增亮|恢复|照亮|看清|还原)"
_ZH_DARKEN_VERBS = r"(?:压暗|调暗|减暗|降低亮度)"
_ZH_OUTSIDE_POS = r"(?:以外|之外|外侧|外面|外部|周围|四周|旁边|附近|背后|身后|后面)"
_ZH_NEG_PREFIX = r"(?:不要|不|别|勿|无需|避免|不希望|不想|不能|不允许)"
_DARK_FG_INTENT_EN_RE = re.compile(
    rf"(?:\b(?:keep|preserve|maintain|leave|retain)\b{_EN_MOD_OPT}\s+\bsilhouettes?\b"
    rf"|\bfor\s+(?:a\s+)?(?:true\s+|dramatic\s+)?silhouettes?\b"
    rf"|\bsilhouette\s+(?:look|effect|style)\b"
    rf"|\b(?:darken|dim|deepen|underexpose)\b{_EN_MOD_OPT}\s+\b{_EN_SUBJ}\b"
    rf"(?!\s*(?:'s\s+)?(?:behind|around|back|background|backdrop|sky)\b)"
    rf"|\bmake\s+(?:the\s+)?{_EN_SUBJ}\s+darker\b"
    rf"|\b(?:lift|brighten|lighten|raise|expose)\b(?:\s+(?:the|a|an|just))*\s+\bonly\b(?:\s+(?:the|a|an|bright))*\s+\b{_EN_BG}\b"
    rf"|\bonly\s+(?:lift|brighten|lighten|raise)\b(?:\s+(?:the|a|an|bright))*\s+\b{_EN_BG}\b"
    rf"|\b{_EN_BG}\s+only\b)",
    re.I,
)
_DARK_FG_INTENT_ZH_RE = re.compile(
    rf"(?:(?:保留|保持|维持|想要|需要|追求|做成|拍出|(?<![不别勿])要){_ZH_MOD_OPT}剪影"
    rf"|{_ZH_DARKEN_VERBS}{_ZH_MOD_OPT}{_ZH_SUBJ}(?!\s*(?:{_ZH_OUTSIDE_POS}|(?:的|\s)*(?:天空|背景|云|环境)))"
    rf"|(?:只|仅|单独){_ZH_BRIGHTEN_ONLY_VERBS}{_ZH_MOD_OPT}{_ZH_BG}"
    rf"(?!\s*(?:中|里|内|前|前面|上|下|旁)?(?:的|\s)*{_ZH_SUBJ}))"
)
_DARK_FG_CONFLICT_EN_RE = re.compile(
    rf"(?:\b(?:lift|brighten|lighten|raise|recover|open\s+up|expose|reveal|bring\s+out)\b{_EN_MOD_OPT}\s+\b(?:{_EN_SUBJ}|silhouettes?|dark\s+foreground|shadows?)\b"
    rf"|\b(?:{_EN_NEG_WORDS})\b[^.;,!?\n]{{0,24}}\b(?:silhouettes?|darken|dim|underexpose)\b)",
    re.I,
)
_DARK_FG_CONFLICT_ZH_RE = re.compile(
    rf"(?:{_ZH_LIFT_VERBS}{_ZH_MOD_OPT}(?:{_ZH_SUBJ}|剪影|暗部|阴影)"
    rf"|(?:把|将)?{_ZH_SUBJ}(?:稍微|略微|适当|再)?{_ZH_LIFT_VERBS}"
    rf"|{_ZH_NEG_PREFIX}(?:再|要|去|把|让|故意|特意)?(?:(?:保留|保持|维持|做|拍)?(?:剪影|{_ZH_DARKEN_VERBS})|{_ZH_SUBJ}{_ZH_DARKEN_VERBS}))"
)


def has_dark_foreground_override_goal(goal: str = "", question: str = "") -> bool:
    """Return True only when user goal/question unambiguously permits dark foreground without conflicting or negated intent."""
    matched = False
    for text in (goal or "", question or ""):
        if not text:
            continue
        norm = text.translate(_CURLY_APOS_TRANS)
        for clause in _CLAUSE_SPLIT_RE.split(norm):
            clause = clause.strip()
            if not clause:
                continue
            if _DARK_FG_CONFLICT_EN_RE.search(clause) or _DARK_FG_CONFLICT_ZH_RE.search(clause):
                return False
            m_en = _DARK_FG_INTENT_EN_RE.search(clause)
            if m_en and not _NEGATION_EN_RE.search(clause[:m_en.start()]):
                matched = True
            m_zh = _DARK_FG_INTENT_ZH_RE.search(clause)
            if m_zh and not _NEGATION_ZH_RE.search(clause[:m_zh.start()]):
                matched = True
    return matched


_ROI_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n。！？])|\n+")
_ROI_CLAUSE_SPLIT_RE = re.compile(
    r"[,;，；、]+|\b(?:but|however|yet|though|although|while)\b|但是|不过|但|而是|反而|却",
    re.I,
)
_ROI_TARGET_EN = r"(?:(?:the|this|that|my)\s+)?(?:(?:selected|marked|highlighted)\s+(?:region|area|box|roi)|roi)"
_ROI_CANCEL_TARGET_EN = rf"(?:{_ROI_TARGET_EN}|it)"
_ROI_POLITE_EN = r"(?:please\s+|(?:i|we)\s+want\s+to\s+)?"
_ROI_QUAL_EN = r"(?:\s+(?:slightly|a\s+bit|a\s+little))?"
_ROI_HEDGE_EN_RE = re.compile(
    r"\b(?:if|unless|whether|maybe|perhaps|possibly|might|could|would|should|probably|"
    r"check(?:ing)?|inspect(?:ing)?|diagnos\w*|audit(?:ing)?|evaluat\w*|measur\w*|"
    r"why|how|or|either|neither|too\s+much|rather\s+than|instead\s+of|"
    r"try|tried|yesterday|said|asked|told)\b",
    re.I,
)
_ROI_LEADING_NEG_EN_RE = re.compile(
    r"(?:^\s*(?:please\s+)?(?:do\s+not|don't|never|avoid|without)\s*,|"
    r"\b(?:anything|everything|nothing)\s+but\b|\bexcept\b)",
    re.I,
)


def _roi_en_brighten_core(target: str) -> str:
    return (
        rf"(?:(?:brighten|lighten|lift|raise|boost)(?:\s+up)?\s+{target}"
        rf"|(?:increase|raise|boost|lift)\s+(?:the\s+)?(?:overall\s+)?(?:brightness|luminance|exposure)\s+(?:of|in)\s+{target}"
        rf"|make\s+{target}\s+(?:brighter|lighter))"
    )


def _roi_en_darken_core(target: str) -> str:
    return (
        rf"(?:(?:darken|dim)(?:\s+down)?\s+{target}"
        rf"|(?:decrease|lower|reduce)\s+(?:the\s+)?(?:overall\s+)?(?:brightness|luminance|exposure)\s+(?:of|in)\s+{target}"
        rf"|make\s+{target}\s+(?:darker|dimmer))"
    )


_ROI_BRIGHTEN_EN_RE = re.compile(rf"{_ROI_POLITE_EN}{_roi_en_brighten_core(_ROI_TARGET_EN)}{_ROI_QUAL_EN}", re.I)
_ROI_DARKEN_EN_RE = re.compile(rf"{_ROI_POLITE_EN}{_roi_en_darken_core(_ROI_TARGET_EN)}{_ROI_QUAL_EN}", re.I)
_ROI_NEG_PREFIX_EN_RE = re.compile(r"^(?:please\s+)?(?:do\s+not|don't|never)\s+", re.I)
_ROI_CANCEL_BRIGHTEN_EN_RE = re.compile(rf"{_roi_en_brighten_core(_ROI_CANCEL_TARGET_EN)}{_ROI_QUAL_EN}", re.I)
_ROI_CANCEL_DARKEN_EN_RE = re.compile(rf"{_roi_en_darken_core(_ROI_CANCEL_TARGET_EN)}{_ROI_QUAL_EN}", re.I)
_ROI_AVOID_BRIGHTEN_EN_RE = re.compile(
    rf"(?:please\s+)?avoid\s+(?:brightening|lightening|lifting|raising|boosting)\s+{_ROI_CANCEL_TARGET_EN}{_ROI_QUAL_EN}",
    re.I,
)
_ROI_AVOID_DARKEN_EN_RE = re.compile(
    rf"(?:please\s+)?avoid\s+(?:darkening|dimming)\s+{_ROI_CANCEL_TARGET_EN}{_ROI_QUAL_EN}",
    re.I,
)
_ROI_HOLD_EN_RE = re.compile(
    rf"(?:please\s+)?(?:keep|leave)\s+(?:{_ROI_TARGET_EN}|it|this)\s+(?:unchanged|as\s+is|the\s+same|untouched|alone)",
    re.I,
)

_ROI_TARGET_ZH = r"(?:(?:这个|该|当前|所选的?|已选的?|框选的?|选中的?)?(?:选区|所选区域|选中区域|框选区域|选择区域))"
_ROI_CANCEL_TARGET_ZH = rf"(?:{_ROI_TARGET_ZH}|它)"
_ROI_POLITE_ZH = r"(?:请|麻烦|帮我|我想|我要)?"
_ROI_QUAL_ZH = r"(?:一点|一些|一下|稍微|略微)?"
_ROI_HEDGE_ZH_RE = re.compile(
    r"(?:是否|要不要|是不是|能否|可否|能不能|可不可以|还是|或者|如果|要是|除非|也许|可能|或许|"
    r"大概|看情况|不一定|检查|查看|诊断|评估|检测|为什么|为何|之前|试过|说过)"
)
_ROI_LEADING_NEG_ZH_RE = re.compile(r"^\s*(?:请|麻烦)?(?:不要|别|勿|千万不要|千万别|绝不要|绝不|不建议)\s*[,，]")
_ROI_BRIGHTEN_ZH_VERBS = r"(?:提亮|调亮|拉亮|增亮|照亮|变亮|弄亮|弄得更亮)"
_ROI_DARKEN_ZH_VERBS = r"(?:压暗|调暗|减暗|弄暗|变暗|弄得更暗)"


def _roi_zh_brighten_core(target: str) -> str:
    return (
        rf"(?:(?:提亮|调亮|拉亮|增亮|照亮){target}{_ROI_QUAL_ZH}"
        rf"|(?:提高|提升|增加){target}的?(?:整体)?(?:亮度|曝光){_ROI_QUAL_ZH}"
        rf"|(?:把|将|让){target}(?:稍微|略微|适当|再)?{_ROI_BRIGHTEN_ZH_VERBS}{_ROI_QUAL_ZH})"
    )


def _roi_zh_darken_core(target: str) -> str:
    return (
        rf"(?:(?:压暗|调暗|减暗|弄暗){target}{_ROI_QUAL_ZH}"
        rf"|(?:降低|减少|压低){target}的?(?:整体)?(?:亮度|曝光){_ROI_QUAL_ZH}"
        rf"|(?:把|将|让){target}(?:稍微|略微|适当|再)?(?:{_ROI_DARKEN_ZH_VERBS}|降低亮度){_ROI_QUAL_ZH})"
    )


_ROI_BRIGHTEN_ZH_RE = re.compile(rf"{_ROI_POLITE_ZH}{_roi_zh_brighten_core(_ROI_TARGET_ZH)}")
_ROI_DARKEN_ZH_RE = re.compile(rf"{_ROI_POLITE_ZH}{_roi_zh_darken_core(_ROI_TARGET_ZH)}")
_ROI_NEG_PREFIX_ZH_RE = re.compile(r"^(?:请)?(?:不要|别|勿|无需|不必|不用|不需要|不能|不建议|避免)(?:再|去)?")
_ROI_CANCEL_BRIGHTEN_ZH_RE = re.compile(_roi_zh_brighten_core(_ROI_CANCEL_TARGET_ZH))
_ROI_CANCEL_DARKEN_ZH_RE = re.compile(_roi_zh_darken_core(_ROI_CANCEL_TARGET_ZH))
_ROI_PASSIVE_NEG_BRIGHTEN_ZH_RE = re.compile(
    rf"{_ROI_CANCEL_TARGET_ZH}(?:不用|不需要|不要|别|无需|不必|不能)(?:再|去)?{_ROI_BRIGHTEN_ZH_VERBS}"
)
_ROI_PASSIVE_NEG_DARKEN_ZH_RE = re.compile(
    rf"{_ROI_CANCEL_TARGET_ZH}(?:不用|不需要|不要|别|无需|不必|不能)(?:再|去)?{_ROI_DARKEN_ZH_VERBS}"
)
_ROI_HOLD_ZH_RE = re.compile(
    rf"(?:请)?(?:(?:保持|保留|维持)(?:{_ROI_TARGET_ZH}|它|这个)?(?:不变|原样)|{_ROI_TARGET_ZH}(?:保持)?(?:不变|原样))"
)


def requested_selected_region_direction(goal: str = "", question: str = "") -> str | None:
    """Limited anchored phrase matcher for direct user requests to brighten/darken the selected region.

    Reads solely user goal/question text (never model output). Matches only an
    allowlist of complete imperative/request clauses with bounded polite
    modifiers; skips reported/quoted text, negation, conflicts, unchanged-region
    holds, hedges, interrogatives, and other targets. Reuses the anchored
    affirmative cores for symmetric negation checks (allowing targeted it/它
    only as cancellations). Not general NLP.
    """
    positive: set[str] = set()
    negated: set[str] = set()
    hold_unchanged = False
    for text in (goal or "", question or ""):
        if not text:
            continue
        norm = unicodedata.normalize("NFKC", str(text)).translate(_CURLY_APOS_TRANS)
        for sentence in _ROI_SENTENCE_SPLIT_RE.split(norm):
            sentence = sentence.strip()
            if not sentence or "?" in sentence or "？" in sentence:
                continue
            if any(ch in sentence for ch in ('"', "\u201c", "\u201d")):
                continue
            if _ROI_LEADING_NEG_EN_RE.search(sentence) or _ROI_LEADING_NEG_ZH_RE.search(sentence):
                continue
            if _ROI_HEDGE_EN_RE.search(sentence) or _ROI_HEDGE_ZH_RE.search(sentence):
                continue
            for raw_clause in _ROI_CLAUSE_SPLIT_RE.split(sentence):
                clause = raw_clause.strip().strip(".!。！")
                if not clause:
                    continue
                if _ROI_HOLD_EN_RE.fullmatch(clause) or _ROI_HOLD_ZH_RE.fullmatch(clause):
                    hold_unchanged = True
                    continue
                if _ROI_AVOID_BRIGHTEN_EN_RE.fullmatch(clause) or _ROI_PASSIVE_NEG_BRIGHTEN_ZH_RE.fullmatch(clause):
                    negated.add("increase")
                    continue
                if _ROI_AVOID_DARKEN_EN_RE.fullmatch(clause) or _ROI_PASSIVE_NEG_DARKEN_ZH_RE.fullmatch(clause):
                    negated.add("decrease")
                    continue
                en_neg = _ROI_NEG_PREFIX_EN_RE.match(clause)
                if en_neg:
                    rem = clause[en_neg.end():]
                    if _ROI_CANCEL_BRIGHTEN_EN_RE.fullmatch(rem):
                        negated.add("increase")
                    elif _ROI_CANCEL_DARKEN_EN_RE.fullmatch(rem):
                        negated.add("decrease")
                    continue
                zh_neg = _ROI_NEG_PREFIX_ZH_RE.match(clause)
                if zh_neg:
                    rem = clause[zh_neg.end():]
                    if _ROI_CANCEL_BRIGHTEN_ZH_RE.fullmatch(rem):
                        negated.add("increase")
                    elif _ROI_CANCEL_DARKEN_ZH_RE.fullmatch(rem):
                        negated.add("decrease")
                    continue
                if _ROI_BRIGHTEN_EN_RE.fullmatch(clause) or _ROI_BRIGHTEN_ZH_RE.fullmatch(clause):
                    positive.add("increase")
                elif _ROI_DARKEN_EN_RE.fullmatch(clause) or _ROI_DARKEN_ZH_RE.fullmatch(clause):
                    positive.add("decrease")
    if hold_unchanged or len(positive) != 1:
        return None
    (direction,) = positive
    if direction in negated:
        return None
    return direction


def measure_preview(pixels) -> dict:
    """Measurements, not diagnoses: a bright pixel is not necessarily a defect."""
    _pixels(pixels)
    result = {}
    for name in REGIONS:
        patch = _region(pixels, name)
        luminance = _display_luminance(patch)
        hi_count = (
            (patch[..., 0] == 255).astype(np.uint8)
            + (patch[..., 1] == 255).astype(np.uint8)
            + (patch[..., 2] == 255).astype(np.uint8)
        )
        lo_count = (
            (patch[..., 0] == 0).astype(np.uint8)
            + (patch[..., 1] == 0).astype(np.uint8)
            + (patch[..., 2] == 0).astype(np.uint8)
        )
        all_near_black = (
            (patch[..., 0] <= NEAR_BLACK_THRESHOLD)
            & (patch[..., 1] <= NEAR_BLACK_THRESHOLD)
            & (patch[..., 2] <= NEAR_BLACK_THRESHOLD)
        )
        result[name] = {
            "mean_luminance": float(luminance.mean()),
            "luminance_p05_p50_p95": [float(v) for v in np.percentile(luminance, [5, 50, 95])],
            "display_ceiling_fraction": float((hi_count >= 1).mean()),
            "all_channels_ceiling_fraction": float((hi_count == 3).mean()),
            "single_channel_ceiling_fraction": float((hi_count == 1).mean()),
            "display_floor_fraction": float((lo_count == 3).mean()),
            "single_channel_floor_fraction": float((lo_count == 1).mean()),
            "all_channels_near_floor_fraction": float(all_near_black.mean()),
            "pixels": int(luminance.size),
        }
    return result


def has_faded_matte_goal(goal: str = "", question: str = "") -> bool:
    """Return True when the user explicitly requests a faded/matte film black lift (negation-aware EN/ZH)."""
    def _normalize(text: str) -> str:
        return str(text or "").replace("\u2019", "'").replace("\u2018", "'").lower()

    def _positive_matches(text: str) -> tuple[bool, bool]:
        saw_any = False
        for clause in _CURVE_CLAUSE_SPLIT_RE.split(text):
            for match in _FADED_MATTE_GOAL_RE.finditer(clause):
                saw_any = True
                prefix = clause[:match.start()][-160:]
                suffix = clause[match.end():][:96]
                if _CURVE_NEGATION_PREFIX_RE.search(prefix) is None and _CURVE_NEGATION_SUFFIX_RE.match(suffix) is None:
                    return True, True
        return saw_any, False

    q_saw, q_pos = _positive_matches(_normalize(question))
    if q_pos:
        return True
    if q_saw and not q_pos:
        return False
    _, g_pos = _positive_matches(_normalize(goal))
    return g_pos


def has_moody_shadow_goal(goal: str = "", question: str = "") -> bool:
    """Return True when the user requests moody/blue-hour/split-tone shadows without asking for shadow detail recovery."""
    def _normalize(text: str) -> str:
        return str(text or "").replace("\u2019", "'").replace("\u2018", "'").lower()

    q_norm = _normalize(question)
    g_norm = _normalize(goal)
    if _SHADOW_PROTECT_EXPLICIT_RE.search(q_norm) or _SHADOW_PROTECT_EXPLICIT_RE.search(g_norm):
        return False

    for text in (q_norm, g_norm):
        for clause in _CURVE_CLAUSE_SPLIT_RE.split(text):
            for match in _SHADOW_LIFT_ACTION_RE.finditer(clause):
                prefix = clause[:match.start()][-48:]
                if _SHADOW_LIFT_NEGATION_RE.search(prefix) is None:
                    return False

    def _positive_matches(text: str) -> tuple[bool, bool]:
        saw_any = False
        for clause in _CURVE_CLAUSE_SPLIT_RE.split(text):
            for match in _MOODY_SHADOW_GOAL_RE.finditer(clause):
                saw_any = True
                prefix = clause[:match.start()][-160:]
                suffix = clause[match.end():][:96]
                if _CURVE_NEGATION_PREFIX_RE.search(prefix) is None and _CURVE_NEGATION_SUFFIX_RE.match(suffix) is None:
                    return True, True
        return saw_any, False

    q_saw, q_pos = _positive_matches(q_norm)
    if q_pos:
        return True
    if q_saw and not q_pos:
        return False
    _, g_pos = _positive_matches(g_norm)
    return g_pos


def _match_positive_clause_goal(
    pattern: re.Pattern[str],
    goal: str = "",
    question: str = "",
    *,
    clause_split_re: re.Pattern[str] = _CURVE_CLAUSE_SPLIT_RE,
    neg_prefix_re: re.Pattern[str] = _CURVE_NEGATION_PREFIX_RE,
    suffix_re: re.Pattern[str] = _COLOR_NEGATION_SUFFIX_RE,
) -> bool:
    def _normalize(text: str) -> str:
        return str(text or "").replace("\u2019", "'").replace("\u2018", "'").lower()

    def _positive_matches(text: str) -> tuple[bool, bool]:
        saw_any = False
        for clause in clause_split_re.split(text):
            for match in pattern.finditer(clause):
                saw_any = True
                prefix = clause[:match.start()][-160:]
                suffix = clause[match.end():][:96]
                if neg_prefix_re.search(prefix) is None and suffix_re.match(suffix) is None:
                    return True, True
        return saw_any, False

    q_saw, q_pos = _positive_matches(_normalize(question))
    if q_pos:
        return True
    if q_saw and not q_pos:
        return False
    _, g_pos = _positive_matches(_normalize(goal))
    return g_pos


def has_creative_color_grade_goal(goal: str = "", question: str = "") -> bool:
    """Return True when the user explicitly requests a creative color grade or split-tone look (negation-aware EN/ZH)."""
    return _match_positive_clause_goal(
        _CREATIVE_COLOR_GRADE_GOAL_RE,
        goal,
        question,
        neg_prefix_re=_COLOR_NEGATION_PREFIX_RE,
    )


def has_skin_tone_protect_goal(goal: str = "", question: str = "") -> bool:
    """Return True when the user asks to preserve natural or clean skin tones (negation-aware EN/ZH)."""
    return _match_positive_clause_goal(
        _SKIN_TONE_PROTECT_GOAL_RE,
        goal,
        question,
        clause_split_re=_COLOR_PROTECT_CLAUSE_SPLIT_RE,
        neg_prefix_re=_COLOR_NEGATION_PREFIX_RE,
    )


def has_neutral_balance_protect_goal(goal: str = "", question: str = "") -> bool:
    """Return True when the user asks for neutral whites/grays, accurate WB, or cast removal (negation-aware EN/ZH)."""
    return _match_positive_clause_goal(
        _NEUTRAL_BALANCE_PROTECT_GOAL_RE,
        goal,
        question,
        clause_split_re=_COLOR_PROTECT_CLAUSE_SPLIT_RE,
        neg_prefix_re=_COLOR_NEGATION_PREFIX_RE,
    )


def _ab_angle_delta_deg(a0: float, b0: float, a1: float, b1: float) -> float:
    """Shortest angular difference (0..180 deg) between two non-neutral CIELAB (a*, b*) vectors."""
    if math.hypot(a0, b0) < 1e-4 or math.hypot(a1, b1) < 1e-4:
        return 180.0
    ang = (math.degrees(math.atan2(b1, a1)) - math.degrees(math.atan2(b0, a0)) + 180.0) % 360.0 - 180.0
    return abs(ang)


def _is_benign_exposure_skin_shift(
    skin_tone: dict[str, Any],
    cg: ColorGrading,
    ro: RawOptions,
    *,
    skin_protect: bool,
    neutral_protect: bool,
    sk_a_lim: float,
) -> bool:
    """Return True when mild skin-band chroma/L* expansion is healthy tonal/vibrance lift rather than cast contamination."""
    sk_da = float(skin_tone.get("delta_a", 0.0))
    sk_db = float(skin_tone.get("delta_b", 0.0))
    sk_shift = float(skin_tone.get("shift_ab", 0.0))
    mean_a = float(skin_tone.get("mean_a", 0.0))
    mean_b = float(skin_tone.get("mean_b", 0.0))
    return bool(
        cg.midtones.is_identity
        and ro.wb_mode != "custom"
        and not skin_protect
        and not neutral_protect
        and sk_da > -sk_a_lim
        and mean_a >= 8.0
        and sk_db >= -1.5
        and _ab_angle_delta_deg(mean_a - sk_da, mean_b - sk_db, mean_a, mean_b) <= 15.0
        and sk_shift <= 8.5
    )


def _rgb_to_lab_luma(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute display-space luma Y and D65 sRGB -> CIELAB (L*, a*, b*, C*) in pure NumPy."""
    srgb = pixels.astype(np.float32) / 255.0
    luma_y = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    x = (0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]) / 0.95047
    y = (0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]) / 1.00000
    z = (0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]) / 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(np.maximum(0.0, x)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(0.0, y)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(0.0, z)), (kappa * z + 16.0) / 116.0)
    lab_l = 116.0 * fy - 16.0
    lab_a = 500.0 * (fx - fy)
    lab_b = 200.0 * (fy - fz)
    chroma = np.hypot(lab_a, lab_b)
    return luma_y, lab_l, lab_a, lab_b, chroma


def _classify_cast_direction(a: float, b: float, *, min_chroma: float = 2.5) -> str:
    chroma = math.hypot(a, b)
    if chroma < min_chroma:
        return "neutral"
    deg = math.degrees(math.atan2(b, a)) % 360.0
    if 25.0 <= deg < 96.0:
        return "warm_amber"
    if 96.0 <= deg < 118.0:
        return "yellow_cast"
    if 118.0 <= deg < 192.0:
        return "green_cast"
    if 192.0 <= deg < 242.0:
        return "teal_cyan"
    if 242.0 <= deg < 295.0:
        return "cool_blue"
    if 295.0 <= deg < 348.0:
        return "magenta_cast"
    return "red_cast"


def _analyze_wb_grading_interaction(
    color_grading: ColorGrading | None,
    raw_options: RawOptions | None,
) -> dict[str, Any]:
    """Measure WB relative gain bias vs 3-way Color Grading wheel tints for conflict/stacking grounding."""
    cg = color_grading if isinstance(color_grading, ColorGrading) else ColorGrading()
    ro = raw_options if isinstance(raw_options, RawOptions) else RawOptions()
    wb_custom = ro.wb_mode == "custom"
    if wb_custom:
        r_g, g_g, b_g = ro.wb_gains
        r_norm = max(1e-4, r_g / max(1e-4, g_g))
        b_norm = max(1e-4, b_g / max(1e-4, g_g))
        wb_warm_log2 = math.log2(r_norm / b_norm)
        wb_tint_log2 = 0.5 * math.log2(r_norm * b_norm)
    else:
        wb_warm_log2 = 0.0
        wb_tint_log2 = 0.0

    active_zones = [name for name in WHEEL_NAMES if not getattr(cg, name).is_identity]
    zone_vecs: dict[str, tuple[float, float]] = {}
    for name in WHEEL_NAMES:
        dr, dg, db = (float(v) for v in _wheel_delta(getattr(cg, name)))
        warm = dr - db
        # dr - dg isolates green/magenta opposition without falsely treating pure yellow (dr == dg, db < 0) as green.
        tint = dr - dg
        zone_vecs[name] = (warm, tint)

    blend_scale = 0.45 + 0.55 * float(cg.blend)
    mid_warm, mid_tint = zone_vecs["midtones"]
    sh_warm, sh_tint = zone_vecs["shadows"]
    hi_warm, hi_tint = zone_vecs["highlights"]
    dom_warm = mid_warm + 0.55 * blend_scale * (sh_warm + hi_warm)
    dom_tint = mid_tint + 0.55 * blend_scale * (sh_tint + hi_tint)

    warm_conflict = (
        wb_custom
        and cg.midtones.saturation >= 0.25
        and abs(wb_warm_log2) >= 0.30
        and abs(mid_warm) >= 0.06
        and (wb_warm_log2 * mid_warm < 0.0)
    )
    tint_conflict = (
        wb_custom
        and cg.midtones.saturation >= 0.25
        and abs(wb_tint_log2) >= 0.14
        and abs(mid_tint) >= 0.04
        and (wb_tint_log2 * mid_tint < 0.0)
    )
    warm_stacking = (
        wb_custom
        and bool(active_zones)
        and abs(wb_warm_log2) >= 0.25
        and abs(dom_warm) >= 0.06
        and (wb_warm_log2 * dom_warm > 0.0)
    )
    tint_stacking = (
        wb_custom
        and bool(active_zones)
        and abs(wb_tint_log2) >= 0.12
        and abs(dom_tint) >= 0.04
        and (wb_tint_log2 * dom_tint > 0.0)
    )

    if warm_conflict or tint_conflict:
        interaction_kind = "conflict"
    elif warm_stacking or tint_stacking:
        interaction_kind = "stacking"
    elif wb_custom and active_zones:
        interaction_kind = "complementary"
    else:
        interaction_kind = "none"

    return {
        "wb_mode": ro.wb_mode,
        "wb_gains": [round(float(v), 4) for v in ro.wb_gains],
        "wb_warm_log2": round(wb_warm_log2, 3),
        "wb_tint_log2": round(wb_tint_log2, 3),
        "grading_active": bool(active_zones),
        "active_zones": active_zones,
        "max_wheel_saturation": round(max(float(getattr(cg, n).saturation) for n in WHEEL_NAMES), 3),
        "midtone_saturation": round(float(cg.midtones.saturation), 3),
        "blend": round(float(cg.blend), 3),
        "balance": round(float(cg.balance), 3),
        "interaction_kind": interaction_kind,
    }


def _compute_zone_and_anchor_stats(
    luma_y: np.ndarray,
    lab_l: np.ndarray,
    lab_a: np.ndarray,
    lab_b: np.ndarray,
    chroma: np.ndarray,
    *,
    anchor_y: np.ndarray | None = None,
    anchor_neutral: np.ndarray | None = None,
    anchor_skin: np.ndarray | None = None,
    ref_a: np.ndarray | None = None,
    ref_b: np.ndarray | None = None,
    ref_c: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    total = int(luma_y.size)
    zone_src = anchor_y if anchor_y is not None else luma_y
    zone_masks = {
        "shadows": (zone_src >= 0.03) & (zone_src < (1.0 / 3.0)),
        "midtones": (zone_src >= (1.0 / 3.0)) & (zone_src <= (2.0 / 3.0)),
        "highlights": (zone_src > (2.0 / 3.0)) & (zone_src <= 0.97),
    }
    zones: dict[str, dict[str, Any]] = {}
    for zname, zmask in zone_masks.items():
        cnt = int(np.count_nonzero(zmask))
        frac = cnt / total if total else 0.0
        if cnt > 0:
            ma = float(lab_a[zmask].mean())
            mb = float(lab_b[zmask].mean())
            mc = math.hypot(ma, mb)
            entry: dict[str, Any] = {
                "available": bool(frac >= 0.01),
                "pixel_fraction": round(frac, 4),
                "mean_a": round(ma, 2),
                "mean_b": round(mb, 2),
                "chroma": round(mc, 2),
                "cast": _classify_cast_direction(ma, mb),
            }
            if ref_a is not None and ref_b is not None and ref_c is not None:
                ba = float(ref_a[zmask].mean())
                bb = float(ref_b[zmask].mean())
                da = ma - ba
                db = mb - bb
                entry["before_mean_a"] = round(ba, 2)
                entry["before_mean_b"] = round(bb, 2)
                entry["delta_a"] = round(da, 2)
                entry["delta_b"] = round(db, 2)
                entry["shift_ab"] = round(math.hypot(da, db), 2)
                entry["chroma_delta"] = round(mc - math.hypot(ba, bb), 2)
        else:
            entry = {
                "available": False,
                "pixel_fraction": 0.0,
                "mean_a": 0.0,
                "mean_b": 0.0,
                "chroma": 0.0,
                "cast": "neutral",
            }
            if ref_a is not None and ref_b is not None and ref_c is not None:
                entry["before_mean_a"] = 0.0
                entry["before_mean_b"] = 0.0
                entry["delta_a"] = 0.0
                entry["delta_b"] = 0.0
                entry["shift_ab"] = 0.0
                entry["chroma_delta"] = 0.0
        zones[zname] = entry

    if anchor_neutral is not None:
        n_mask = anchor_neutral
    else:
        n_mask = (chroma <= (NEUTRAL_ANCHOR_CHROMA_MAX + 2.0)) & (luma_y >= 0.10) & (luma_y <= 0.90)
    n_cnt = int(np.count_nonzero(n_mask))
    n_frac = n_cnt / total if total else 0.0
    if n_cnt > 0 and n_frac >= 0.03:
        na = float(lab_a[n_mask].mean())
        nb = float(lab_b[n_mask].mean())
        nc = math.hypot(na, nb)
        neutral_gray: dict[str, Any] = {
            "available": True,
            "pixel_fraction": round(n_frac, 4),
            "mean_a": round(na, 2),
            "mean_b": round(nb, 2),
            "chroma": round(nc, 2),
            "cast": _classify_cast_direction(na, nb),
        }
        if ref_a is not None and ref_b is not None:
            bna = float(ref_a[n_mask].mean())
            bnb = float(ref_b[n_mask].mean())
            da, db = na - bna, nb - bnb
            neutral_gray["delta_a"] = round(da, 2)
            neutral_gray["delta_b"] = round(db, 2)
            neutral_gray["shift_ab"] = round(math.hypot(da, db), 2)
            neutral_gray["chroma_delta"] = round(nc - math.hypot(bna, bnb), 2)
    else:
        neutral_gray = {
            "available": False,
            "pixel_fraction": round(n_frac, 4),
            "mean_a": 0.0,
            "mean_b": 0.0,
            "chroma": 0.0,
            "cast": "neutral",
        }
        if ref_a is not None:
            neutral_gray["delta_a"] = 0.0
            neutral_gray["delta_b"] = 0.0
            neutral_gray["shift_ab"] = 0.0
            neutral_gray["chroma_delta"] = 0.0

    if anchor_skin is not None:
        s_mask = anchor_skin
    else:
        hue_ab = np.degrees(np.arctan2(lab_b, lab_a)) % 360.0
        s_mask = (
            (lab_l >= 22.0)
            & (lab_l <= 88.0)
            & (lab_a >= 4.0)
            & (lab_a <= 28.0)
            & (lab_b >= 6.0)
            & (lab_b <= 34.0)
            & (chroma >= 8.0)
            & (chroma <= 42.0)
            & (hue_ab >= 20.0)
            & (hue_ab <= 72.0)
        )
    s_cnt = int(np.count_nonzero(s_mask))
    s_frac = s_cnt / total if total else 0.0
    if s_cnt > 0 and s_frac >= 0.04:
        sa = float(lab_a[s_mask].mean())
        sb = float(lab_b[s_mask].mean())
        sc = math.hypot(sa, sb)
        skin_tone: dict[str, Any] = {
            "available": True,
            "pixel_fraction": round(s_frac, 4),
            "mean_a": round(sa, 2),
            "mean_b": round(sb, 2),
            "chroma": round(sc, 2),
        }
        if ref_a is not None and ref_b is not None:
            bsa = float(ref_a[s_mask].mean())
            bsb = float(ref_b[s_mask].mean())
            da, db = sa - bsa, sb - bsb
            skin_tone["delta_a"] = round(da, 2)
            skin_tone["delta_b"] = round(db, 2)
            skin_tone["shift_ab"] = round(math.hypot(da, db), 2)
    else:
        skin_tone = {
            "available": False,
            "pixel_fraction": round(s_frac, 4),
            "mean_a": 0.0,
            "mean_b": 0.0,
            "chroma": 0.0,
        }
        if ref_a is not None:
            skin_tone["delta_a"] = 0.0
            skin_tone["delta_b"] = 0.0
            skin_tone["shift_ab"] = 0.0

    return zones, neutral_gray, skin_tone


def measure_color_balance_shift(
    pixels: np.ndarray,
    *,
    before_pixels: np.ndarray | None = None,
    color_grading: ColorGrading | None = None,
    before_color_grading: ColorGrading | None = None,
    raw_options: RawOptions | None = None,
    before_raw_options: RawOptions | None = None,
    goal: str = "",
    question: str = "",
) -> dict[str, Any]:
    """Pure-NumPy 3-zone CIELAB cast, neutral-gray anchor, skin-tone shift, and WB+grading grounding."""
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
    ):
        raise ValueError("Color balance inspection requires a non-empty H x W x 3 uint8 RGB array.")
    if before_pixels is not None and (
        not isinstance(before_pixels, np.ndarray)
        or before_pixels.dtype != np.uint8
        or before_pixels.shape != pixels.shape
    ):
        raise ValueError("Before pixels for color balance comparison must match current H x W x 3 uint8 shape.")

    y1, l1, a1, b1, c1 = _rgb_to_lab_luma(pixels)
    creative_intent = has_creative_color_grade_goal(goal, question)
    skin_protect = has_skin_tone_protect_goal(goal, question)
    neutral_protect = has_neutral_balance_protect_goal(goal, question)
    wb_interaction = _analyze_wb_grading_interaction(color_grading, raw_options)

    cg = color_grading if isinstance(color_grading, ColorGrading) else ColorGrading()
    ro = raw_options if isinstance(raw_options, RawOptions) else RawOptions()
    has_active_controls = (not cg.is_identity) or (ro.wb_mode == "custom")

    if before_pixels is None:
        zones, neutral_gray, skin_tone = _compute_zone_and_anchor_stats(y1, l1, a1, b1, c1)
        mid = zones["midtones"]
        sh = zones["shadows"]
        hi = zones["highlights"]
        issues: list[str] = []
        if wb_interaction["interaction_kind"] == "conflict":
            issues.append("wb_grading_conflict")
        if has_active_controls:
            if neutral_gray["available"] and neutral_gray["chroma"] >= 9.0 and not creative_intent:
                issues.append("neutral_gray_shift")
            single_mid_lim = 20.0 if ((not cg.is_identity) and cg.midtones.saturation <= 0.28 and ro.wb_mode != "custom" and not neutral_protect) else 14.0
            if mid["available"] and (
                (abs(mid["mean_a"]) >= 8.5 and not creative_intent)
                or (mid["chroma"] >= single_mid_lim and not creative_intent)
            ):
                issues.append("midtone_cast")

        if "wb_grading_conflict" in issues:
            kind = "wb_grading_conflict"
        elif "neutral_gray_shift" in issues:
            kind = "neutral_gray_shift"
        elif "midtone_cast" in issues:
            kind = "midtone_cast"
        elif has_active_controls and creative_intent:
            kind = "creative_grade_intent"
        elif (not cg.is_identity) and (
            (not cg.shadows.is_identity) or (not cg.highlights.is_identity) or cg.midtones.saturation <= 0.28
        ):
            kind = "split_tone_clean"
        elif not has_active_controls:
            kind = "neutral"
        elif mid["available"] and mid["chroma"] >= 5.5 and (not neutral_gray["available"] or neutral_gray["chroma"] >= 5.5):
            kind = "creative_grade_intent" if creative_intent else "midtone_cast"
        else:
            kind = "split_tone_clean" if not cg.is_identity else "neutral"

        if mid["available"] and mid["cast"] != "neutral" and (has_active_controls or mid["chroma"] >= 5.5):
            dom_cast = mid["cast"]
        elif neutral_gray["available"] and neutral_gray["cast"] != "neutral":
            dom_cast = neutral_gray["cast"]
        elif sh["available"] and sh["cast"] != "neutral" and (has_active_controls or sh["chroma"] >= 5.5):
            dom_cast = sh["cast"]
        elif hi["available"] and hi["cast"] != "neutral" and (has_active_controls or hi["chroma"] >= 5.5):
            dom_cast = hi["cast"]
        else:
            dom_cast = "neutral"

        return {
            "color_balance_kind": kind,
            "dominant_cast": dom_cast,
            "issues": issues,
            "zones": zones,
            "neutral_gray": neutral_gray,
            "skin_tone": skin_tone,
            "wb_grading_interaction": wb_interaction,
            "creative_grade_intent": creative_intent,
            "neutral_protect_intent": neutral_protect,
            "skin_protect_intent": skin_protect,
            "cast_reduced": False,
            "cast_overshoot": False,
        }

    # Comparison mode: anchor masks on `before_pixels` so pure luminance changes do not fabricate cast shifts.
    y0, l0, a0, b0, c0 = _rgb_to_lab_luma(before_pixels)
    anchor_neutral = (c0 <= NEUTRAL_ANCHOR_CHROMA_MAX) & (y0 >= 0.10) & (y0 <= 0.90)
    hue0 = np.degrees(np.arctan2(b0, a0)) % 360.0
    anchor_skin = (
        (l0 >= 22.0)
        & (l0 <= 88.0)
        & (a0 >= 4.0)
        & (a0 <= 28.0)
        & (b0 >= 6.0)
        & (b0 <= 34.0)
        & (c0 >= 8.0)
        & (c0 <= 42.0)
        & (hue0 >= 20.0)
        & (hue0 <= 72.0)
    )
    zones, neutral_gray, skin_tone = _compute_zone_and_anchor_stats(
        y1,
        l1,
        a1,
        b1,
        c1,
        anchor_y=y0,
        anchor_neutral=anchor_neutral,
        anchor_skin=anchor_skin,
        ref_a=a0,
        ref_b=b0,
        ref_c=c0,
    )
    mid = zones["midtones"]
    sh = zones["shadows"]
    hi = zones["highlights"]

    prev_cg = before_color_grading if isinstance(before_color_grading, ColorGrading) else ColorGrading()
    prev_ro = before_raw_options if isinstance(before_raw_options, RawOptions) else RawOptions()
    grading_or_wb_changed = (cg != prev_cg) or (ro != prev_ro)
    mild_split_only = (
        cg.midtones.is_identity
        and ro.wb_mode != "custom"
        and not neutral_protect
        and wb_interaction["max_wheel_saturation"] <= 0.30
    )

    # Detect cast-correction sign-reversal overshoot on midtones / whole frame.
    if mid["available"]:
        ba_m, bb_m = mid["before_mean_a"], mid["before_mean_b"]
        aa_m, ab_m = mid["mean_a"], mid["mean_b"]
    else:
        ba_m, bb_m = float(a0.mean()), float(b0.mean())
        aa_m, ab_m = float(a1.mean()), float(b1.mean())
    bc_m = math.hypot(ba_m, bb_m)
    ac_m = math.hypot(aa_m, ab_m)
    creative_unforced_grade = bool(
        creative_intent and not neutral_protect and ro == prev_ro and ro.wb_mode != "custom"
    )
    cast_overshoot = bool(
        bc_m >= 4.0
        and ac_m >= 5.5
        and ((ba_m * aa_m + bb_m * ab_m) < 0.0)
        and not creative_unforced_grade
    )
    cast_reduced = bool(
        bc_m >= 4.5
        and (ac_m - bc_m) <= -2.0
        and not cast_overshoot
    )

    issues = []
    if wb_interaction["interaction_kind"] == "conflict" and (grading_or_wb_changed or not cg.is_identity):
        issues.append("wb_grading_conflict")

    if skin_tone["available"]:
        sk_shift = skin_tone["shift_ab"]
        sk_da = skin_tone["delta_a"]
        sk_db = skin_tone["delta_b"]
        sk_a_lim = 2.6 if skin_protect else SKIN_SHIFT_GREEN_MAGENTA_WARN_A
        sk_ab_lim = 3.8 if skin_protect else SKIN_SHIFT_WARN_AB
        benign_exposure_warm = _is_benign_exposure_skin_shift(
            skin_tone,
            cg,
            ro,
            skin_protect=skin_protect,
            neutral_protect=neutral_protect,
            sk_a_lim=sk_a_lim,
        )
        red_excess_reduced = bool(cast_reduced and ba_m > 4.0 and skin_tone["mean_a"] >= 4.0)
        if (
            (sk_da < -sk_a_lim and not red_excess_reduced)
            or sk_da > (sk_a_lim + 1.4)
            or (sk_shift > sk_ab_lim and not cast_reduced and not benign_exposure_warm)
            or (sk_db < -sk_ab_lim and not cast_reduced)
        ):
            issues.append("skin_tone_shift")

    if neutral_gray["available"]:
        ng_shift = neutral_gray["shift_ab"]
        ng_da = abs(neutral_gray["delta_a"])
        ng_lim = (
            3.5
            if neutral_protect
            else (
                NEUTRAL_SHIFT_CREATIVE_MAX_AB
                if creative_intent
                else (11.0 if mild_split_only else NEUTRAL_SHIFT_WARN_AB)
            )
        )
        ng_a_lim = MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A if creative_intent else 4.5
        if cast_overshoot or (ng_shift > ng_lim) or (not neutral_protect and ng_da > ng_a_lim):
            issues.append("neutral_gray_shift")

    if mid["available"]:
        md_shift = mid["shift_ab"]
        md_da = abs(mid["delta_a"])
        mid_ang = _ab_angle_delta_deg(ba_m, bb_m, aa_m, ab_m)
        same_hue_existing_sat = bool(
            mild_split_only
            and bc_m >= 6.0
            and ac_m >= bc_m
            and mid_ang <= 12.0
            and (ac_m * math.sin(math.radians(mid_ang))) <= 5.5
        )
        md_ab_lim = (
            4.5
            if neutral_protect
            else (
                24.0
                if (creative_intent or same_hue_existing_sat)
                else (11.0 if mild_split_only else MIDTONE_CAST_WARN_AB)
            )
        )
        md_a_lim = (
            3.0
            if neutral_protect
            else (
                MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A
                if creative_intent
                else (6.0 if same_hue_existing_sat else (4.5 if mild_split_only else MIDTONE_GREEN_MAGENTA_WARN_A))
            )
        )
        if cast_overshoot or (not cast_reduced and (md_shift > md_ab_lim or md_da > md_a_lim)):
            issues.append("midtone_cast")

    # Even when midtones are narrow/absent, catch strong WB overshoot on whole-frame color.
    if not issues and cast_overshoot:
        issues.append("midtone_cast")

    if "wb_grading_conflict" in issues:
        kind = "wb_grading_conflict"
    elif "skin_tone_shift" in issues:
        kind = "skin_tone_shift"
    elif "neutral_gray_shift" in issues:
        kind = "neutral_gray_shift"
    elif "midtone_cast" in issues:
        kind = "midtone_cast"
    elif creative_intent and (has_active_controls or grading_or_wb_changed):
        kind = "creative_grade_intent"
    elif (not cg.is_identity) and not issues:
        kind = "split_tone_clean"
    else:
        kind = "neutral"

    if mid["available"] and mid["cast"] != "neutral" and (mid["shift_ab"] >= 2.0 or mid["chroma"] >= 5.5 or has_active_controls):
        dom_cast = mid["cast"]
    elif neutral_gray["available"] and neutral_gray["cast"] != "neutral":
        dom_cast = neutral_gray["cast"]
    elif sh["available"] and sh["cast"] != "neutral" and (has_active_controls or sh["chroma"] >= 5.5):
        dom_cast = sh["cast"]
    elif hi["available"] and hi["cast"] != "neutral" and (has_active_controls or hi["chroma"] >= 5.5):
        dom_cast = hi["cast"]
    else:
        dom_cast = "neutral"

    return {
        "color_balance_kind": kind,
        "dominant_cast": dom_cast,
        "issues": issues,
        "zones": zones,
        "neutral_gray": neutral_gray,
        "skin_tone": skin_tone,
        "wb_grading_interaction": wb_interaction,
        "creative_grade_intent": creative_intent,
        "neutral_protect_intent": neutral_protect,
        "skin_protect_intent": skin_protect,
        "cast_reduced": cast_reduced,
        "cast_overshoot": cast_overshoot,
    }


def analyze_rgb_curve(
    points: Any,
    *,
    contrast: float = 0.0,
    goal: str = "",
    question: str = "",
    pixels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure pure-NumPy RGB curve monotonicity, endpoints, shadow/highlight crush, and midtone slope."""
    validated = validate_curve(points)
    if isinstance(contrast, bool) or not isinstance(contrast, (int, float, np.integer, np.floating)):
        raise ValueError("Contrast must be a finite number between -1 and 1.")
    c_val = float(contrast)
    if not math.isfinite(c_val) or not -1.0 <= c_val <= 1.0:
        raise ValueError("Contrast must be a finite number between -1 and 1.")

    pts = np.asarray(validated, dtype=np.float64)
    cx = pts[:, 0]
    cy = pts[:, 1]
    dx = np.diff(cx)
    dy = np.diff(cy)
    slopes = dy / dx

    black_y = float(cy[0])
    white_y = float(cy[-1])
    max_abs_dev = float(np.max(np.abs(cy - cx)))
    is_identity = bool(max_abs_dev <= 1e-6)
    min_slope = float(np.min(slopes))
    max_slope = float(np.max(slopes))
    is_monotonic = bool(min_slope >= -1e-4)
    inversion_count = int(np.count_nonzero(slopes < -1e-4))

    mid_mask = (cx[1:] > 0.20) & (cx[:-1] < 0.80)
    midtone_max_slope = float(np.max(slopes[mid_mask])) if bool(np.any(mid_mask)) else max_slope
    y25, y75 = np.interp([0.25, 0.75], cx, cy)
    midtone_span_slope = float((y75 - y25) / 0.50)
    effective_midtone_slope = float(midtone_max_slope * (2.0 ** c_val))

    # Piecewise-linear x extent where output stays at or below the near-black shelf (y <= 0.01).
    shadow_crush_x = 0.0
    if cy[0] <= 0.01 + 1e-12:
        for idx in range(len(cx) - 1):
            x0, x1 = float(cx[idx]), float(cx[idx + 1])
            y0, y1 = float(cy[idx]), float(cy[idx + 1])
            if y1 <= 0.01 + 1e-12:
                shadow_crush_x = x1
                continue
            if y0 <= 0.01 + 1e-12 < y1 and (y1 - y0) > 1e-12:
                shadow_crush_x = x0 + ((0.01 - y0) / (y1 - y0)) * (x1 - x0)
            break

    # Symmetric highlight clip shelf where output reaches >= 0.99 prior to x = 1.0.
    highlight_clip_span = 0.0
    if cy[-1] >= 0.99 - 1e-12:
        x_hi = 1.0
        for idx in range(len(cx) - 2, -1, -1):
            x0, x1 = float(cx[idx]), float(cx[idx + 1])
            y0, y1 = float(cy[idx]), float(cy[idx + 1])
            if y0 >= 0.99 - 1e-12:
                x_hi = x0
                continue
            if y0 < 0.99 - 1e-12 <= y1 and (y1 - y0) > 1e-12:
                x_hi = x1 - ((y1 - 0.99) / (y1 - y0)) * (x1 - x0)
            break
        highlight_clip_span = max(0.0, 1.0 - x_hi)

    matte_goal = has_faded_matte_goal(goal, question)
    issues: list[str] = []
    if not is_monotonic:
        issues.append("non_monotonic")
    if black_y > CURVE_WASHED_BLACK_THRESHOLD and ((not matte_goal) or black_y > CURVE_MATTE_MAX_BLACK_Y):
        issues.append("washed_black")
    if shadow_crush_x > CURVE_SHADOW_CRUSH_X_THRESHOLD:
        issues.append("crushed_shadows")
    if not is_identity and (
        midtone_max_slope > CURVE_MIDTONE_SLOPE_THRESHOLD
        or max_slope > CURVE_MAX_SLOPE_THRESHOLD
        or (c_val > 0.0 and effective_midtone_slope > CURVE_EFFECTIVE_SLOPE_THRESHOLD)
    ):
        issues.append("steep_midtone_slope")

    matte_film_intent = bool(
        CURVE_WASHED_BLACK_THRESHOLD < black_y <= CURVE_MATTE_MAX_BLACK_Y
        and matte_goal
        and not issues
    )
    if issues:
        status = issues[0]
    elif matte_film_intent:
        status = "matte_film_intent"
    elif is_identity:
        status = "identity"
    else:
        status = "clean"

    out: dict[str, Any] = {
        "point_count": len(validated),
        "is_identity": is_identity,
        "status": status,
        "issues": issues,
        "black_point_y": round(black_y, 4),
        "white_point_y": round(white_y, 4),
        "max_abs_deviation": round(max_abs_dev, 4),
        "is_monotonic": is_monotonic,
        "inversion_count": inversion_count,
        "min_slope": round(min_slope, 4),
        "max_slope": round(max_slope, 4),
        "midtone_max_slope": round(midtone_max_slope, 4),
        "midtone_span_slope": round(midtone_span_slope, 4),
        "contrast": round(c_val, 4),
        "effective_midtone_slope": round(effective_midtone_slope, 4),
        "shadow_crush_x": round(shadow_crush_x, 4),
        "highlight_clip_span": round(highlight_clip_span, 4),
        "matte_goal_detected": matte_goal,
        "matte_film_intent": matte_film_intent,
    }
    if pixels is not None:
        if (
            not isinstance(pixels, np.ndarray)
            or pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[2] != 3
            or min(pixels.shape[:2]) < 1
        ):
            raise ValueError("Curve preview tonal stats require a non-empty H x W x 3 uint8 RGB array.")
        srgb = pixels.astype(np.float32) / 255.0
        luma_enc = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
        p05_v, p10_v, p50_v, p90_v, p95_v = (float(v) for v in np.percentile(luma_enc, [5, 10, 50, 90, 95]))
        luma_u8 = np.clip(np.rint(luma_enc * 255.0), 0, 255).astype(np.uint8)
        counts = np.bincount(luma_u8.ravel(), minlength=256)
        lo_bin = max(51, int(math.ceil(p10_v * 255.0)))
        hi_bin = min(204, int(math.floor(p90_v * 255.0)))
        if hi_bin - lo_bin >= 24 and int(luma_u8.size) >= 256:
            band_counts = counts[lo_bin : hi_bin + 1]
            empty_mid = float(np.count_nonzero(band_counts == 0) / band_counts.size)
        else:
            empty_mid = 0.0
        out["preview_tonal_stats"] = {
            "min_luma": round(float(luma_enc.min()), 4),
            "p05_luma": round(p05_v, 4),
            "p50_luma": round(p50_v, 4),
            "p95_luma": round(p95_v, 4),
            "empty_midtone_bin_fraction": round(empty_mid, 4),
        }
    return out


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        num = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None
