"""
基于“硬币参照物”的物体面积估算。

核心思路（像素标定）：
- 同一张图中同时拍到硬币与被测物体；
- 在图像中分别求出硬币像素面积 s0 与物体像素面积 s1；
- 用硬币真实面积（cm²）作为比例尺：area = s1 * coin_area_cm2 / s0。

本模块做了两层策略：
- 优先：分割后二值图中取“两个最大的外轮廓”，圆形度更高者视为硬币；
- 兜底：当硬币与物体粘连/分割失败导致外轮廓不足 2 个时，用 HoughCircles 直接找硬币圆。
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans
from pathlib import Path


def _circularity(contour: np.ndarray) -> float:
    # 圆形度：越接近 1 越像圆。用于区分“硬币”与“叶片/物体”等非圆形轮廓。
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri <= 1e-6:
        return 0.0
    return float(4 * np.pi * area / (peri * peri))


def _resolve_image_path(path: str) -> str:
    """
    解析图片路径，使其对“从任意工作目录运行脚本”更稳健。

    规则：
    - 绝对路径：直接使用
    - 相对路径：先按当前工作目录解析；若不存在，再按项目根目录解析
    """
    p = Path(path)
    if p.is_absolute():
        return str(p)
    if p.exists():
        return str(p.resolve())
    # 本文件位于 <repo>/src/area_measure/area_measure.py
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / p
    return str(candidate)


def _load_blue_channel(path: str) -> np.ndarray:
    resolved = _resolve_image_path(path)
    # 为了“更干净”的输出与更强的 Windows 兼容性，这里统一使用
    # fromfile + imdecode 读取（避免 cv2.imread 在中文路径/某些 JPEG 上报警告或失败）。
    try:
        buf = np.fromfile(resolved, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}（已解析为: {resolved}）")
    img = cv2.pyrDown(img)
    img = cv2.pyrDown(img)
    # 只取 B 通道：在一些“绿色叶片+浅色背景”的场景下，B 通道对前景/背景区分更明显。
    # 注意：这不是通用最优，换拍摄条件可能要改为灰度/HSV/自适应阈值等策略。
    return img[1:, 1:, 0]


def _kmeans_binary(gray: np.ndarray) -> np.ndarray:
    # 用像素强度做一维 KMeans(k=2) 聚类得到二值图。
    # 关键点：不要依赖 label 的编号（0/1 会互换），而是选“均值更亮”的簇当作前景。
    flat = gray.reshape(-1, 1).astype(np.float32)
    km = KMeans(n_clusters=2, n_init=10, random_state=0)
    labels = km.fit_predict(flat)
    bright = int(np.argmax(km.cluster_centers_.ravel()))
    out = np.zeros(gray.size, dtype=np.uint8)
    out[labels == bright] = 255
    return out.reshape(gray.shape)


def _morph_clean(binary: np.ndarray) -> np.ndarray:
    # 形态学清理：先闭运算填小洞/断裂，再开运算去小噪点。
    # iterations 是经验值，适配当前图像分辨率与噪声水平；换相机/距离可能需要调整。
    k = np.ones((2, 2), np.uint8)
    x = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=5)
    return cv2.morphologyEx(x, cv2.MORPH_OPEN, k, iterations=8)


def _coin_and_object_contours(
    contours: list, height: int, width: int
) -> Tuple[np.ndarray, np.ndarray]:
    # 过滤很小的噪声轮廓，避免“最大片段”被噪点干扰。
    min_area = max(100.0, 0.0002 * height * width)
    big = [c for c in contours if cv2.contourArea(c) >= min_area]
    if len(big) < 2:
        raise ValueError(
            f"有效轮廓不足 2 个（当前 {len(big)}），请检查光照、背景或与硬币是否分离。"
        )
    # 取面积最大的两个外轮廓：假设它们对应“硬币 + 物体”（背景已被分割掉）。
    big.sort(key=cv2.contourArea, reverse=True)
    a, b = big[0], big[1]
    # 圆形度更高者视为硬币；另一者视为被测物体。
    if _circularity(a) >= _circularity(b):
        return a, b
    return b, a


def _show(name: str, img: np.ndarray) -> None:
    cv2.imshow(name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _detect_coin_circle(gray: np.ndarray) -> Tuple[Tuple[int, int], int]:
    """
    在灰度图中检测硬币圆，返回 (center, radius)。
    这是“轮廓不足”时的兜底策略：当硬币与物体粘连导致只剩一个外轮廓时仍可标定。
    """
    # HoughCircles 对噪声较敏感，先做中值滤波更稳。
    blur = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min(gray.shape) // 6),
        param1=120,
        param2=30,
        minRadius=max(8, min(gray.shape) // 30),
        maxRadius=min(gray.shape) // 3,
    )
    if circles is None or circles.size == 0:
        raise ValueError("未检测到硬币圆（HoughCircles 失败）。")
    circles = np.uint16(np.around(circles))
    best = max(circles[0], key=lambda x: int(x[2]))
    center = (int(best[0]), int(best[1]))
    radius = int(best[2])
    return center, radius


def measure_area(
    image_path: str,
    coin_area_cm2: float = 4.90,
    show_steps: bool = False,
) -> Dict[str, Any]:
    """
    估算物体真实面积（cm²）。

    参数：
    - image_path: 输入图片路径（建议同一张图包含硬币与被测物体）
    - coin_area_cm2: 硬币真实面积（cm²），用于标定比例尺
    - show_steps: 是否显示中间结果窗口（便于调参/排错）
    """
    gray = _load_blue_channel(image_path)
    h, w = gray.shape

    if show_steps:
        _show("Grayscale_graph", gray)

    binary = _kmeans_binary(gray)
    if show_steps:
        _show("blackAndWhite", binary)

    cleaned = _morph_clean(binary)
    if show_steps:
        _show("blackAndWhiteNew", cleaned)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 优先走“两个大轮廓”策略；不足 2 个时走硬币圆检测兜底。
    # 常见触发兜底的情况：硬币与物体接触粘连、形态学把两者连成一块、或分割把其中一者抹掉。
    try:
        coin_c, leaf_c = _coin_and_object_contours(contours, h, w)

        coin_mask = np.zeros((h, w), dtype=np.uint8)
        (cx, cy), rad = cv2.minEnclosingCircle(coin_c)
        center = (int(cx), int(cy))
        r = int(rad)
        # 用外接圆填充作为硬币像素面积：对“硬币边缘不完整/轮廓有缺口”的情况更稳。
        cv2.circle(coin_mask, center, r, 255, thickness=-1)
        s0 = int(cv2.countNonZero(coin_mask))

        leaf_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(leaf_mask, [leaf_c], -1, 255, thickness=-1)
        s1 = int(cv2.countNonZero(leaf_mask))
    except ValueError:
        # 兜底：先找硬币圆，硬币区域作为标尺；再在“去掉硬币的前景”里找最大连通域当物体。
        center, r = _detect_coin_circle(gray)

        coin_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(coin_mask, center, r, 255, thickness=-1)
        s0 = int(cv2.countNonZero(coin_mask))

        # 在前景中“扣掉硬币区域”，剩余最大的外轮廓视为被测物体。
        obj_mask = cleaned.copy()
        obj_mask[coin_mask > 0] = 0
        if show_steps:
            _show("foreground_without_coin", obj_mask)

        obj_contours, _ = cv2.findContours(
            obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not obj_contours:
            raise ValueError("去除硬币区域后未找到物体轮廓，请检查分割效果。")
        leaf_c = max(obj_contours, key=cv2.contourArea)

        leaf_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(leaf_mask, [leaf_c], -1, 255, thickness=-1)
        s1 = int(cv2.countNonZero(leaf_mask))

    if show_steps:
        vis = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(vis, [leaf_c], -1, 255, thickness=1)
        _show("contour_target", vis)
        vis2 = vis.copy()
        cv2.circle(vis2, center, r, 255, thickness=1)
        _show("contour_coin", vis2)
        _show("pading_coin", coin_mask)
        _show("pading_target", leaf_mask)

    if s0 == 0:
        area_cm2 = float("nan")
    else:
        # 像素标定：物体像素面积 / 硬币像素面积 * 硬币真实面积
        area_cm2 = s1 * coin_area_cm2 / s0

    print(f"硬币像素面积：{s0} 物品像素面积：{s1} 物品实际面积：{area_cm2} cm^2")
    return {"s0": s0, "s1": s1, "area_cm2": area_cm2}


def main_cli() -> None:
    p = argparse.ArgumentParser(description="基于硬币参照物的物体面积测量")
    p.add_argument(
        "--image",
        "-i",
        default="data/p1.jpg",
        help="输入图片路径（建议放到 data/ 目录）",
    )
    p.add_argument(
        "--coin-area",
        type=float,
        default=4.90,
        help="硬币真实面积（cm²）",
    )
    p.add_argument("--no-show", action="store_true", help="不显示中间步骤窗口")
    args = p.parse_args()
    measure_area(
        args.image,
        coin_area_cm2=args.coin_area,
        show_steps=not args.no_show,
    )


if __name__ == "__main__":
    main_cli()

