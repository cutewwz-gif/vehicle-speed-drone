# -*- coding: utf-8 -*-
"""
optical_flow.py
对应要求「五、光流和 Homography 优化」

流程：
  YOLO/跟踪车辆框 → mask(车=0, 背景=255)
  → goodFeaturesToTrack(仅背景)
  → calcOpticalFlowPyrLK
  → findHomography(RANSAC)
  → 补偿：真实位移 = 当前车位点 - H(上一帧车位点)

车辆位置使用底部中心点（与 speed.box_ground_point 一致）。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from speed import box_ground_point


class OpticalFlowCompensator:
    """LK 光流 + RANSAC Homography 的无人机背景运动补偿。"""

    def __init__(self) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.last_H: Optional[np.ndarray] = None
        self._refresh_params()

    def _refresh_params(self) -> None:
        self.lk_params = dict(
            winSize=config.OF_WIN_SIZE,
            maxLevel=config.OF_MAX_LEVEL,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.feature_params = dict(
            maxCorners=int(config.OF_MAX_CORNERS),
            qualityLevel=config.OF_QUALITY_LEVEL,
            minDistance=config.OF_MIN_DISTANCE,
            blockSize=config.OF_BLOCK_SIZE,
        )

    def reset(self) -> None:
        self.prev_gray = None
        self.last_H = None

    @staticmethod
    def _make_background_mask(
        shape_hw: Tuple[int, int],
        vehicle_boxes: Sequence[Sequence[float]],
        margin: Optional[int] = None,
    ) -> np.ndarray:
        """
        mask：车辆区域=0，背景=255。
        车辆角点不参与背景运动估计。
        """
        if margin is None:
            margin = int(getattr(config, "VEHICLE_MASK_MARGIN", 20))
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        for box in vehicle_boxes:
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w - 1, x2 + margin)
            y2 = min(h - 1, y2 + margin)
            if x2 > x1 and y2 > y1:
                mask[y1 : y2 + 1, x1 : x2 + 1] = 0
        return mask

    def estimate_homography(
        self,
        frame_bgr: np.ndarray,
        vehicle_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[np.ndarray]:
        """估计上一帧→当前帧背景 Homography（仅背景特征点）。"""
        self._refresh_params()
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        scale = float(getattr(config, "OF_SCALE", 0.0) or 0.0)
        if scale <= 0:
            h0, w0 = gray_full.shape[:2]
            m = max(h0, w0)
            if m >= 3000:
                scale = 0.25
            elif m >= 1600:
                scale = 0.5
            else:
                scale = 1.0
        scale = min(max(scale, 0.1), 1.0)

        if scale < 1.0:
            gray = cv2.resize(
                gray_full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        else:
            gray = gray_full

        if self.prev_gray is None:
            self.prev_gray = gray
            self.last_H = None
            return None

        # --- 五：车辆 mask，只在背景选点 ---
        mask = None
        if vehicle_boxes is not None:
            scaled_boxes = [
                [
                    float(b[0]) * scale,
                    float(b[1]) * scale,
                    float(b[2]) * scale,
                    float(b[3]) * scale,
                ]
                for b in vehicle_boxes
            ]
            mask = self._make_background_mask(gray.shape[:2], scaled_boxes)

        p0 = cv2.goodFeaturesToTrack(self.prev_gray, mask=mask, **self.feature_params)
        if p0 is None or len(p0) < config.MIN_INLIER_POINTS:
            self.prev_gray = gray
            self.last_H = None
            return None

        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, p0, None, **self.lk_params
        )
        p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, p1, None, **self.lk_params
        )
        if p1 is None or st is None or p0_back is None or st_back is None:
            self.prev_gray = gray
            self.last_H = None
            return None

        st = st.reshape(-1)
        st_back = st_back.reshape(-1)
        p0_r = p0.reshape(-1, 2)
        p1_r = p1.reshape(-1, 2)
        p0_back_r = p0_back.reshape(-1, 2)
        fb = np.linalg.norm(p0_r - p0_back_r, axis=1)
        good = (st == 1) & (st_back == 1) & (fb < 1.5)
        prev_pts = p0_r[good]
        curr_pts = p1_r[good]
        if len(prev_pts) < config.MIN_INLIER_POINTS:
            self.prev_gray = gray
            self.last_H = None
            return None

        H_s, inliers = cv2.findHomography(
            prev_pts,
            curr_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.HOMOGRAPHY_RANSAC_THRESH,
        )
        self.prev_gray = gray
        if H_s is None or inliers is None:
            self.last_H = None
            return None
        if int(inliers.reshape(-1).sum()) < config.MIN_INLIER_POINTS:
            self.last_H = None
            return None

        if scale < 1.0:
            S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], dtype=np.float64)
            S_inv = np.array(
                [[1.0 / scale, 0, 0], [0, 1.0 / scale, 0], [0, 0, 1]], dtype=np.float64
            )
            H = S_inv @ H_s @ S
        else:
            H = H_s

        self.last_H = H
        return H

    @staticmethod
    def warp_points(points_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

    def compensate_displacement(
        self,
        prev_xy: Tuple[float, float],
        curr_xy: Tuple[float, float],
        H: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        if H is None:
            H = self.last_H
        if H is None:
            return float(curr_xy[0] - prev_xy[0]), float(curr_xy[1] - prev_xy[1])
        predicted = self.warp_points(np.array([prev_xy], dtype=np.float64), H)[0]
        return float(curr_xy[0] - predicted[0]), float(curr_xy[1] - predicted[1])

    def compensate_box(
        self,
        prev_box: Sequence[float],
        curr_box: Sequence[float],
        H: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        三+五：对车辆底部中心做 Homography 补偿，返回真实像素位移。
        """
        return self.compensate_displacement(
            box_ground_point(prev_box),
            box_ground_point(curr_box),
            H=H,
        )
