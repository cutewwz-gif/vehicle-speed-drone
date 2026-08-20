# -*- coding: utf-8 -*-
"""
speed.py
对应要求「二、真实速度计算」+「三、车底触地点」+「四、静止过滤」

相机模型（参数全部来自 config.py）：
  f_pixel = FOCAL_LENGTH_MM / SENSOR_WIDTH_MM * IMAGE_WIDTH * FOCAL_MULTIPLIER
  distance_meter = pixel_distance * CAMERA_HEIGHT / f_pixel
  speed_mps = distance_meter / delta_time
  speed_kmh = speed_mps * 3.6

车辆位置使用底部中心：x=(x1+x2)/2, y=y2（俯视更接近地面接触点）
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Sequence, Tuple

import config


def box_ground_point(box: Sequence[float]) -> Tuple[float, float]:
    """
    三、车辆底部中心点（地面接触近似）：
      x = (x1 + x2) / 2
      y = y2
    """
    x1, y1, x2, y2 = map(float, box[:4])
    return (x1 + x2) * 0.5, y2


def get_image_size() -> Tuple[int, int]:
    return int(config.IMAGE_WIDTH), int(config.IMAGE_HEIGHT)


def get_principal_point() -> Tuple[float, float]:
    if config.USE_CONFIG_PRINCIPAL_POINT:
        return float(config.CX), float(config.CY)
    w, h = get_image_size()
    return w / 2.0, h / 2.0


def focal_length_px(
    focal_mm: Optional[float] = None,
    sensor_width_mm: Optional[float] = None,
    image_width: Optional[int] = None,
    focal_multiplier: Optional[float] = None,
) -> float:
    """f_pixel = FOCAL_LENGTH_MM / SENSOR_WIDTH_MM * IMAGE_WIDTH * FOCAL_MULTIPLIER"""
    focal_mm = config.FOCAL_LENGTH_MM if focal_mm is None else focal_mm
    sensor_width_mm = (
        config.SENSOR_WIDTH_MM if sensor_width_mm is None else sensor_width_mm
    )
    image_width = config.IMAGE_WIDTH if image_width is None else image_width
    focal_multiplier = (
        config.FOCAL_MULTIPLIER if focal_multiplier is None else focal_multiplier
    )
    if sensor_width_mm <= 0 or image_width <= 0:
        raise ValueError("SENSOR_WIDTH_MM 与 IMAGE_WIDTH 必须为正数")
    return (
        float(focal_mm)
        / float(sensor_width_mm)
        * float(image_width)
        * float(focal_multiplier)
    )


def pixel_to_meter(
    pixel_distance: float,
    camera_height: Optional[float] = None,
    f_pixel: Optional[float] = None,
) -> float:
    """distance_meter = pixel_distance * CAMERA_HEIGHT / f_pixel"""
    camera_height = config.CAMERA_HEIGHT if camera_height is None else camera_height
    if f_pixel is None:
        f_pixel = focal_length_px()
    if f_pixel <= 0:
        raise ValueError("f_pixel 必须为正数")
    return float(pixel_distance) * float(camera_height) / float(f_pixel)


def speed_mps(distance_meter: float, delta_time: float) -> float:
    if delta_time <= 1e-9:
        return 0.0
    return float(distance_meter) / float(delta_time)


def speed_kmh_from_mps(speed_m_s: float) -> float:
    return float(speed_m_s) * 3.6


def compute_speed_kmh(
    pixel_distance: float,
    delta_time: float,
    camera_height: Optional[float] = None,
    f_pixel: Optional[float] = None,
) -> float:
    dist_m = pixel_to_meter(pixel_distance, camera_height=camera_height, f_pixel=f_pixel)
    return speed_kmh_from_mps(speed_mps(dist_m, delta_time))


class SpeedEstimator:
    """
    四、速度稳定：
      - speed_history[id] 滑动平均
      - 像素位移过小 或 速度 < MIN_SPEED_KMH → 置 0
    """

    def __init__(self, window: Optional[int] = None) -> None:
        self.window = int(window if window is not None else config.SPEED_SMOOTH_WINDOW)
        # speed_history[id]
        self.speed_history: Dict[int, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._last_speed: Dict[int, float] = {}

    def reset(self) -> None:
        self.speed_history.clear()
        self._last_speed.clear()

    def update(
        self,
        track_id: int,
        dx_px: float,
        dy_px: float,
        delta_time: float,
    ) -> float:
        pixel_distance = float((dx_px * dx_px + dy_px * dy_px) ** 0.5)

        # 静止判断：像素位移阈值
        if pixel_distance < float(config.MIN_PIXEL_DISPLACEMENT):
            raw_kmh = 0.0
        else:
            f_px = focal_length_px()  # 每次读最新 config → 改高度/焦距自动生效
            raw_kmh = compute_speed_kmh(pixel_distance, delta_time, f_pixel=f_px)

        hist = self.speed_history[track_id]
        hist.append(raw_kmh)
        filtered = sum(hist) / len(hist)

        # 静止判断：速度阈值（解决停车仍显示 0.5~1 km/h）
        if filtered < float(config.MIN_SPEED_KMH):
            filtered = 0.0

        self._last_speed[track_id] = filtered
        return filtered

    def get(self, track_id: int) -> float:
        return float(self._last_speed.get(track_id, 0.0))

    def drop(self, track_id: int) -> None:
        self.speed_history.pop(track_id, None)
        self._last_speed.pop(track_id, None)
