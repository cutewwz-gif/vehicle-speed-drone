# -*- coding: utf-8 -*-
"""
tracker.py
对应老师要求「一、目标检测与跟踪」中的 ByteTrack 部分

功能：
- 多目标跟踪，每辆车保持稳定 ID
- 支持多车同时测速
- 检测跳帧时：无检测帧仍用卡尔曼预测维持轨迹（配合 DETECT_INTERVAL）

实现基于 Ultralytics 内置 BYTETracker（新版接口接收 Boxes 对象）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import config


@dataclass
class TrackResult:
    """单条跟踪结果，供主程序画框与测速使用。"""

    track_id: int
    box: Tuple[float, float, float, float]  # x1,y1,x2,y2
    conf: float
    cls_id: int
    cls_name: str


def _try_import_bytetracker():
    """兼容不同 ultralytics 版本的 BYTETracker 导入路径。"""
    try:
        from ultralytics.trackers.byte_tracker import BYTETracker  # type: ignore

        return BYTETracker
    except Exception:
        from ultralytics.tracker.trackers.byte_tracker import BYTETracker  # type: ignore

        return BYTETracker


def _make_tracker_args(frame_rate: float):
    """构造 BYTETracker 所需参数对象。"""
    try:
        from ultralytics.utils import IterableSimpleNamespace  # type: ignore
    except Exception:
        try:
            from ultralytics.cfg import IterableSimpleNamespace  # type: ignore
        except Exception:

            class IterableSimpleNamespace:  # type: ignore
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

    # track_buffer 与帧率相关：约保留 track_buffer 帧
    return IterableSimpleNamespace(
        track_high_thresh=config.TRACK_HIGH_THRESH,
        track_low_thresh=config.TRACK_LOW_THRESH,
        new_track_thresh=config.NEW_TRACK_THRESH,
        track_buffer=config.TRACK_BUFFER,
        match_thresh=config.MATCH_THRESH,
        fuse_score=True,
        frame_rate=frame_rate,
    )


def _empty_boxes(orig_shape: Tuple[int, int]):
    """构造空的 Ultralytics Boxes，供跳帧/无检测时更新跟踪器。"""
    from ultralytics.engine.results import Boxes

    data = torch.zeros((0, 6), dtype=torch.float32)
    return Boxes(data, orig_shape=orig_shape)


def detections_to_boxes(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    orig_shape: Tuple[int, int],
):
    """
    将 numpy 检测结果转为 Ultralytics Boxes。
    Boxes 数据列: x1,y1,x2,y2,conf,cls
    """
    from ultralytics.engine.results import Boxes

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return _empty_boxes(orig_shape)

    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32)
    confs = np.asarray(confs, dtype=np.float32).reshape(-1)
    cls_ids = np.asarray(cls_ids, dtype=np.float32).reshape(-1)
    data = np.concatenate(
        [boxes_xyxy, confs.reshape(-1, 1), cls_ids.reshape(-1, 1)], axis=1
    )
    return Boxes(torch.as_tensor(data, dtype=torch.float32), orig_shape=orig_shape)


class ByteTrackerWrapper:
    """
    ByteTrack 封装。
    - update(boxes, frame): 有 YOLO 检测时更新（Boxes 或空）
    - predict_only(frame): 无检测跳帧时仅预测（维持 ID）
    """

    def __init__(self, frame_rate: float = 30.0, names: Optional[Dict[int, str]] = None):
        BYTETracker = _try_import_bytetracker()
        self.frame_rate = float(frame_rate)
        self.names = names or {}
        args = _make_tracker_args(self.frame_rate)
        try:
            self.tracker = BYTETracker(args=args, frame_rate=self.frame_rate)
        except TypeError:
            try:
                self.tracker = BYTETracker(args)
            except TypeError:
                self.tracker = BYTETracker(args=args)

    def reset(self, frame_rate: Optional[float] = None) -> None:
        if frame_rate is not None:
            self.frame_rate = float(frame_rate)
        BYTETracker = _try_import_bytetracker()
        args = _make_tracker_args(self.frame_rate)
        try:
            self.tracker = BYTETracker(args=args, frame_rate=self.frame_rate)
        except TypeError:
            try:
                self.tracker = BYTETracker(args)
            except TypeError:
                self.tracker = BYTETracker(args=args)

    def set_names(self, names: Dict[int, str]) -> None:
        self.names = names

    @staticmethod
    def detections_to_array(
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        cls_ids: np.ndarray,
    ) -> np.ndarray:
        """兼容旧接口：组装 (N,6) xyxy+conf+cls。"""
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32)
        confs = np.asarray(confs, dtype=np.float32).reshape(-1, 1)
        cls_ids = np.asarray(cls_ids, dtype=np.float32).reshape(-1, 1)
        return np.concatenate([boxes_xyxy, confs, cls_ids], axis=1)

    def _parse_tracks(self, tracks: Any) -> List[TrackResult]:
        """
        解析 BYTETracker.update 返回值。
        格式: [x1,y1,x2,y2, track_id, score, cls, idx]
        """
        results: List[TrackResult] = []
        if tracks is None:
            return results

        arr = np.asarray(tracks)
        if arr.size == 0:
            return results
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        for row in arr:
            if row.shape[0] < 7:
                continue
            x1, y1, x2, y2 = map(float, row[0:4])
            track_id = int(row[4])
            conf = float(row[5]) if row.shape[0] > 5 else 0.0
            cls_id = int(row[6]) if row.shape[0] > 6 else 0
            cls_name = str(self.names.get(cls_id, f"class_{cls_id}"))
            results.append(
                TrackResult(
                    track_id=track_id,
                    box=(x1, y1, x2, y2),
                    conf=conf,
                    cls_id=cls_id,
                    cls_name=cls_name,
                )
            )
        return results

    def update(
        self,
        dets: Any,
        frame: np.ndarray,
    ) -> List[TrackResult]:
        """
        用当前帧检测结果更新跟踪器。

        dets 可为：
        - Ultralytics Boxes
        - numpy (N,6) xyxy+conf+cls
        - None / 空
        """
        h, w = frame.shape[:2]
        orig_shape = (h, w)

        if dets is None:
            boxes_obj = _empty_boxes(orig_shape)
        elif hasattr(dets, "conf") and hasattr(dets, "xywh"):
            boxes_obj = dets
        else:
            arr = np.asarray(dets, dtype=np.float32)
            if arr.size == 0:
                boxes_obj = _empty_boxes(orig_shape)
            else:
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                boxes_obj = detections_to_boxes(
                    arr[:, 0:4], arr[:, 4], arr[:, 5], orig_shape
                )

        tracks = self.tracker.update(boxes_obj, img=frame)
        return self._parse_tracks(tracks)

    def predict_only(self, frame: np.ndarray) -> List[TrackResult]:
        """
        跳帧优化（四、实时性能）：本帧不跑 YOLO。

        注意：不能对 BYTETracker 喂空检测，否则所有轨迹会在一帧内被标为 lost。
        这里仅做卡尔曼预测并返回当前激活轨迹，保持 ID 连续。
        """
        tr = self.tracker
        tr.frame_id += 1

        # 对已确认轨迹做运动预测
        activated = [t for t in tr.tracked_stracks if t.is_activated]
        if activated:
            tr.multi_predict(activated)

        return self._parse_tracks(tr._format_output())

    def update_with_pseudo(
        self,
        frame: np.ndarray,
        prev_tracks: List[TrackResult],
        H: Optional[np.ndarray] = None,
    ) -> List[TrackResult]:
        """
        可选：用上一帧轨迹（可经 Homography 投影）作为伪检测更新跟踪器。
        比纯预测更能抵抗跳帧导致的漂移。
        """
        if not prev_tracks:
            return self.predict_only(frame)

        boxes = []
        confs = []
        cls_ids = []
        for t in prev_tracks:
            x1, y1, x2, y2 = t.box
            if H is not None:
                pts = np.array(
                    [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64
                )
                import cv2

                warped = cv2.perspectiveTransform(pts, H)[0]
                xs = warped[:, 0]
                ys = warped[:, 1]
                x1, x2 = float(xs.min()), float(xs.max())
                y1, y2 = float(ys.min()), float(ys.max())
            boxes.append([x1, y1, x2, y2])
            confs.append(max(float(t.conf), config.TRACK_HIGH_THRESH))
            cls_ids.append(float(t.cls_id))

        boxes_obj = detections_to_boxes(
            np.asarray(boxes, dtype=np.float32),
            np.asarray(confs, dtype=np.float32),
            np.asarray(cls_ids, dtype=np.float32),
            orig_shape=frame.shape[:2],
        )
        return self.update(boxes_obj, frame)


def filter_target_classes(
    boxes: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    names: Dict[int, str],
    target_classes: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 config.TARGET_CLASSES 过滤；空列表表示不过滤。"""
    target_classes = (
        list(config.TARGET_CLASSES) if target_classes is None else list(target_classes)
    )
    if not target_classes:
        return boxes, confs, cls_ids

    allow = {c.lower() for c in target_classes}
    keep = []
    for i, cid in enumerate(cls_ids):
        name = str(names.get(int(cid), "")).lower()
        if name in allow or str(int(cid)) in allow:
            keep.append(i)

    if not keep:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    idx = np.asarray(keep, dtype=np.int32)
    return boxes[idx], confs[idx], cls_ids[idx]
