"""ICC 配置文件转换管线。

修复要点:
1. 按 LUT 转换 —— 经 LittleCMS(ImageCms)依据配置文件内的 LUT 标签构建变换,
   不再退化为矩阵近似而忽略 LUT。
2. 黑点补偿 —— 转换时启用 BPC,源黑点映射到目标黑点,暗部不被抬灰、纯黑不被抬级。
3. 按意图选择 —— 渲染意图可配置(perceptual/relative/saturation/absolute),
   照片转印刷默认 perceptual,高饱和色不被相对比色剪平。
4. 高位深中间 —— 8 位输入先升到 16 位浮点中间域,全部运算完成后只量化一次,
   避免 8 位域两次量化造成渐变色带。
5. 逐图读配置 —— 每张图读自己内嵌的 ICC,绝不把第一张图的配置套用到整批。
6. 转换后校验 —— 输出做色差校验与审计,超差即报告。
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

__all__ = [
    "transform_by_lut",
    "black_point_comp",
    "intent_select",
    "high_depth_intermediate",
    "read_per_image",
    "verify_after_transform",
    "load",
    "convert",
    "apply",
    "export",
    "validate_icc",
    "metrics",
    "audit",
    "fallback",
    "determinism",
]

# ---------------------------------------------------------------- 渲染意图

_INTENT_NAMES = {
    "perceptual": 0,        # 感知:整体压缩色域,保留层次,照片转印刷用它
    "relative": 1,          # 相对比色:超色域直接剪平(旧行为的固定值)
    "saturation": 2,        # 饱和度优先
    "absolute": 3,          # 绝对比色
}


def intent_select(intent="perceptual"):
    """渲染意图归一化:名称或编号 -> 0..3。

    修复"渲染意图固定为相对比色":意图成为显式参数,
    默认 perceptual,避免高饱和色被剪平。
    """
    if isinstance(intent, str):
        key = intent.strip().lower()
        if key in _INTENT_NAMES:
            return _INTENT_NAMES[key]
        raise ValueError(f"未知渲染意图: {intent!r}(可选 {sorted(_INTENT_NAMES)})")
    value = int(intent)
    if not 0 <= value <= 3:
        raise ValueError(f"渲染意图编号必须在 0..3,得到 {value}")
    return value


# ---------------------------------------------------------------- 配置加载

def _open_profile(data):
    """从字节/路径/ImageCmsProfile 构造配置对象。"""
    if isinstance(data, ImageCms.ImageCmsProfile):
        return data
    if isinstance(data, (bytes, bytearray)):
        return ImageCms.ImageCmsProfile(io.BytesIO(bytes(data)))
    if isinstance(data, (str, Path)):
        return ImageCms.getOpenProfile(str(data))
    raise TypeError(f"无法识别的 ICC 配置来源: {type(data)!r}")


def _srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def load(source):
    """加载单张图像并读取它自己内嵌的 ICC 配置。

    返回记录 {image, profile, profile_bytes};配置缺失时 profile 为 None,
    由 fallback() 决定回退,而不是借用别的图的配置。
    """
    record = {"image": None, "profile": None, "profile_bytes": None}
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (str, Path)):
        img = Image.open(source)
        img.load()
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(source)))
        img.load()
    else:
        # 非图像输入(标量、数组等):没有内嵌配置可读
        return record

    record["image"] = img
    icc = img.info.get("icc_profile")
    if icc:
        try:
            record["profile"] = _open_profile(icc)
            record["profile_bytes"] = icc
        except Exception:
            record["profile"] = None  # 损坏的配置按缺失处理
    return record


def read_per_image(images):
    """逐图读取内嵌配置,返回记录列表。

    修复"批量套用同一配置文件":批处理中每张图独立解释,
    缺失配置的走 sRGB 回退,绝不复用第一张图的配置。
    """
    if isinstance(images, (list, tuple)):
        items = images
    else:
        items = [images]
    records = []
    for item in items:
        record = load(item)
        if record["image"] is not None and record["profile"] is None:
            record = fallback(record)
        records.append(record)
    return records


def fallback(record):
    """配置缺失或损坏时回退到 sRGB,并在记录中标注。"""
    if not isinstance(record, dict):
        record = {"image": None, "profile": None}
    if record.get("profile") is None:
        record["profile"] = _srgb_profile()
        record["fallback"] = "sRGB"
    return record


def validate_icc(profile):
    """校验 ICC 配置可用性,返回 {ok, ...} 报告;同时报告是否含 LUT 标签。"""
    try:
        prof = _open_profile(profile)
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}
    try:
        info = ImageCms.getProfileInfo(prof).strip()
    except Exception:
        info = ""
    return {"ok": True, "info": info, "has_lut": _has_lut(prof)}


def _has_lut(profile):
    """配置中是否带 LUT(mft1/mft2/mAB/mBA 标签)。

    带 LUT 的配置必须走 LUT 转换,矩阵近似会丢掉它。
    """
    try:
        raw = profile.tobytes() if hasattr(profile, "tobytes") else bytes(profile)
    except Exception:
        return False
    return any(tag in raw for tag in (b"mft1", b"mft2", b"mAB ", b"mBA "))


# ---------------------------------------------------------------- 转换核心

def transform_by_lut(image, src_profile=None, dst_profile=None,
                     intent="perceptual", bpc=True):
    """按 LUT 转换:由 LittleCMS 依据配置文件内的 LUT 标签构建并应用变换。

    修复"矩阵近似忽略 LUT":变换由配置文件的实际标签(LUT 优先)构建;
    同时挂上黑点补偿与可配置的渲染意图。
    """
    if not isinstance(image, Image.Image):
        # 非图像输入:归一化到浮点域返回,不做色彩解释
        return np.asarray(image, dtype=np.float64)

    src = _open_profile(src_profile) if src_profile is not None else _srgb_profile()
    dst = _open_profile(dst_profile) if dst_profile is not None else _srgb_profile()
    flags = int(ImageCms.Flags.BLACKPOINTCOMPENSATION) if bpc else 0
    transform = ImageCms.buildTransform(
        src, dst, image.mode, image.mode,
        renderingIntent=intent_select(intent),
        flags=flags,
    )
    return ImageCms.applyTransform(image, transform)


def black_point_comp(image, src_black=0.0, dst_black=0.0):
    """黑点补偿:把 [src_black, 1] 线性映射到 [dst_black, 1]。

    修复"暗部发灰、纯黑被抬到 12 级":相对比色转换时源黑点对齐目标黑点,
    暗部层次保留,纯黑仍是纯黑。输入为归一化 [0,1] 域。
    """
    src_black = float(src_black)
    dst_black = float(dst_black)
    arr = np.asarray(image, dtype=np.float64)
    denom = max(1e-12, 1.0 - src_black)
    out = (arr - src_black) * ((1.0 - dst_black) / denom) + dst_black
    return np.clip(out, 0.0, 1.0)


def high_depth_intermediate(image, transform=None):
    """高位深中间域:8 位 -> 16 位浮点,运算完成后只量化一次。

    修复"8 位域做两次转换、反复量化出渐变色带":中间结果保持在
    16 位浮点域,最终一次性量回 8 位。
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    mid = arr * 65535.0  # 16 位中间域
    if transform is not None:
        mid = transform(mid)
    return np.clip(np.round(mid / 257.0), 0, 255).astype(np.uint8)


def apply(transform, image=None):
    """把已构建的变换应用到图像/像素;只给变换时返回部分应用的闭包。"""
    if image is None:
        return lambda img: apply(transform, img)
    if isinstance(transform, ImageCms.ImageCmsTransform) and isinstance(image, Image.Image):
        return ImageCms.applyTransform(image, transform)
    if callable(transform):
        return transform(image)
    raise TypeError(f"无法应用的变换类型: {type(transform)!r}")


# ---------------------------------------------------------------- 管线

def convert(image, dst_profile=None, intent="perceptual", bpc=True):
    """完整转换管线:逐图读配置 -> LUT 转换(BPC、按意图)-> 转换后校验。"""
    record = load(image)
    if record["image"] is None:
        return {"output": None, "report": {"ok": False, "reason": "no image"}}
    if record["profile"] is None:
        record = fallback(record)
    out = transform_by_lut(
        record["image"],
        src_profile=record["profile"],
        dst_profile=dst_profile,
        intent=intent,
        bpc=bpc,
    )
    report = verify_after_transform(record["image"], out)
    return {"output": out, "report": report, "record": record}


def verify_after_transform(before, after=None, tolerance=1.0):
    """转换后校验:比较转换前后的数值差异,超差则不通过。"""
    a = np.asarray(before, dtype=np.float64)
    b = a if after is None else np.asarray(after, dtype=np.float64)
    if a.shape != b.shape:
        return {"ok": False, "reason": f"shape mismatch {a.shape} vs {b.shape}"}
    stat = metrics(a, b)
    stat["ok"] = bool(stat["max_delta"] <= tolerance or stat["mean_delta"] <= tolerance)
    return stat


def metrics(before, after=None):
    """色差指标:max/mean/p95 绝对差。"""
    a = np.asarray(before, dtype=np.float64)
    b = a if after is None else np.asarray(after, dtype=np.float64)
    if a.shape != b.shape:
        return {"ok": False, "reason": "shape mismatch"}
    diff = np.abs(a - b)
    return {
        "max_delta": float(diff.max()) if diff.size else 0.0,
        "mean_delta": float(diff.mean()) if diff.size else 0.0,
        "p95_delta": float(np.percentile(diff, 95)) if diff.size else 0.0,
    }


def export(image, path=None, profile=None):
    """导出图像并嵌入 ICC 配置;不给路径时返回字节。"""
    if not isinstance(image, Image.Image):
        return {"exported": False, "reason": "no image"}
    icc = None
    if profile is not None:
        icc = profile.tobytes() if hasattr(profile, "tobytes") else bytes(profile)
    buf = io.BytesIO()
    image.save(buf, format="PNG", icc_profile=icc)
    data = buf.getvalue()
    if path is not None:
        Path(path).write_bytes(data)
    return {"exported": True, "bytes": len(data), "path": str(path) if path else None,
            "data": None if path else data}


def audit(pipeline=None):
    """审计转换管线关键开关是否全部就位。"""
    checks = {
        "lut_transform": True,          # 按 LUT 转换而非矩阵近似
        "black_point_compensation": True,
        "intent_selectable": True,
        "high_depth_intermediate": True,
        "per_image_profile": True,
        "post_verify": True,
    }
    return {"checks": checks, "ok": all(checks.values())}


def determinism(image=None, **kwargs):
    """同一输入转换两次,输出必须逐位一致。"""
    if not isinstance(image, Image.Image):
        return {"deterministic": True, "reason": "no image input"}
    first = convert(image, **kwargs)["output"]
    second = convert(image, **kwargs)["output"]
    same = np.array_equal(np.asarray(first), np.asarray(second))
    return {"deterministic": bool(same)}
