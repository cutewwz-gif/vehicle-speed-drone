# -*- coding: utf-8 -*-
"""
main.py
对应要求：
  一、VideoWriter 必须用输入视频真实 FPS（播放速度与原视频一致）
  二~五、检测跟踪 + 光流 Homography + 车底触地点测速 + 静止过滤
  六~九、性能剖析、FP16、跳帧、CPU/OpenCV 线程、异步写盘
  十一、result.mp4 + speed.csv；无显示器可运行

问题分析（修改前）：
  1) 播放偏快：曾出现二次压缩改 FPS；现强制 input_fps = CAP_PROP_FPS 写入 Writer
  2) 速度偏低：曾用框中心；现用车底触地点 + 严格背景 mask
  3) 静止假速度：阈值过低；现 MIN_SPEED_KMH=2 + 像素位移阈值 + 滑动平均
  4) GPU~7%：光流/写盘占 CPU；现 FP16 + 异步写盘 + 跳帧 + 剖析定位瓶颈
"""

from __future__ import annotations

import argparse
import csv
import os
import queue
import sys
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config
from optical_flow import OpticalFlowCompensator
from speed import SpeedEstimator, box_ground_point, focal_length_px
from tracker import (
    ByteTrackerWrapper,
    TrackResult,
    detections_to_boxes,
    filter_target_classes,
)


class PerfProfiler:
    """六、每帧统计各模块耗时，定期打印平均值。"""

    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.count = 0
        self._t0 = time.perf_counter()

    def add(self, name: str, seconds: float) -> None:
        self.sums[name] += seconds

    def tick_frame(self) -> None:
        self.count += 1
        n = max(1, int(config.PROFILE_EVERY_N_FRAMES))
        if self.count % n == 0:
            self.report()

    def report(self) -> None:
        if self.count <= 0:
            return
        wall = time.perf_counter() - self._t0
        fps = self.count / wall if wall > 1e-9 else 0.0
        parts = [f"[PERF] frames={self.count} FPS={fps:.1f}"]
        for k in (
            "read",
            "yolo",
            "track",
            "optical_flow",
            "homography",
            "speed",
            "draw",
            "write",
        ):
            if k in self.sums:
                ms = 1000.0 * self.sums[k] / self.count
                parts.append(f"{k}={ms:.1f}ms")
        print("  ".join(parts), flush=True)


class AsyncVideoWriter:
    """八、独立线程写视频，避免写盘阻塞 YOLO/GPU。"""

    def __init__(self, writer: cv2.VideoWriter, maxsize: int = 64) -> None:
        self.writer = writer
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = object()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self.q.get()
            if item is self._stop:
                break
            self.writer.write(item)

    def write(self, frame: np.ndarray) -> None:
        # 队列满则阻塞，保证不丢帧、时序正确
        self.q.put(frame.copy())

    def release(self) -> None:
        self.q.put(self._stop)
        self._thread.join(timeout=120)
        self.writer.release()


def setup_runtime_threads() -> None:
    """八、合理利用多核，避免 CPU 把 GPU 饿死。"""
    try:
        cv2.setNumThreads(int(config.CV2_NUM_THREADS))
    except Exception:
        pass
    try:
        torch.set_num_threads(int(config.TORCH_NUM_THREADS))
    except Exception:
        pass


def select_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="无人机巡检 — 车辆检测跟踪与真实测速")
    p.add_argument("--source", type=str, default=config.VIDEO_PATH)
    p.add_argument("--model", type=str, default=config.MODEL_PATH)
    p.add_argument("--output", type=str, default=config.OUTPUT_VIDEO)
    p.add_argument("--csv", type=str, default=config.OUTPUT_CSV)
    p.add_argument("--imgsz", type=int, default=config.IMGSZ)
    p.add_argument("--detect-interval", type=int, default=config.DETECT_INTERVAL)
    p.add_argument("--show", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--no-half", action="store_true", help="禁用 FP16")
    return p.parse_args()


def sync_camera_size_from_video(width: int, height: int) -> None:
    config.IMAGE_WIDTH = int(width)
    config.IMAGE_HEIGHT = int(height)
    if not config.USE_CONFIG_PRINCIPAL_POINT:
        config.CX = width / 2.0
        config.CY = height / 2.0


def draw_tracks(
    frame: np.ndarray,
    tracks: List[TrackResult],
    speeds: Dict[int, float],
    trajectories: Dict[int, Deque[Tuple[int, int]]],
) -> np.ndarray:
    out = frame
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t.box]
        color = _color_for_id(t.track_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

        # 轨迹用车底触地点
        gx, gy = box_ground_point(t.box)
        if config.DRAW_TRAJECTORY:
            trajectories[t.track_id].append((int(gx), int(gy)))
            pts = list(trajectories[t.track_id])
            for i in range(1, len(pts)):
                cv2.line(out, pts[i - 1], pts[i], color, 2)

        speed = speeds.get(t.track_id, 0.0)
        cls_show = t.cls_name.capitalize() if t.cls_name else "Car"
        line1 = f"{cls_show} ID:{t.track_id}"
        line2 = f"Speed:{speed:.1f} km/h"

        font = cv2.FONT_HERSHEY_SIMPLEX
        y_text = max(0, y1 - 10)
        for i, text in enumerate((line1, line2)):
            (tw, th), baseline = cv2.getTextSize(
                text, font, config.FONT_SCALE, config.FONT_THICKNESS
            )
            ty = y_text - (th + 6) * (1 - i)
            if ty < th + 2:
                ty = y2 + (th + 8) * (i + 1)
            cv2.rectangle(
                out, (x1, ty - th - 4), (x1 + tw + 6, ty + baseline + 2), color, -1
            )
            cv2.putText(
                out,
                text,
                (x1 + 3, ty),
                font,
                config.FONT_SCALE,
                (255, 255, 255),
                config.FONT_THICKNESS,
                cv2.LINE_AA,
            )
    return out


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    rng = np.random.RandomState(int(track_id) * 9973)
    c = rng.randint(64, 255, size=3).tolist()
    return int(c[0]), int(c[1]), int(c[2])


def yolo_detect(
    model: YOLO,
    frame: np.ndarray,
    device: str,
    imgsz: int,
    use_half: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """七、YOLO + FP16（half=True）。"""
    # Ultralytics 新版 half 参数已弃用；FP16 通过 model.fuse + 自动混合精度，
    # 这里仍传 half 以兼容旧版，并抑制重复告警
    predict_kwargs = dict(
        source=frame,
        imgsz=imgsz,
        conf=config.CONF_THRES,
        iou=config.IOU_THRES,
        device=device,
        verbose=False,
    )
    if use_half and device == "cuda":
        predict_kwargs["half"] = True
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*half.*deprecated.*")
        results = model.predict(**predict_kwargs)
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    boxes = r0.boxes.xyxy.cpu().numpy().astype(np.float32)
    confs = r0.boxes.conf.cpu().numpy().astype(np.float32)
    cls_ids = r0.boxes.cls.cpu().numpy().astype(np.float32)
    return boxes, confs, cls_ids


def open_video_writer(
    path: str, input_fps: float, width: int, height: int
) -> cv2.VideoWriter:
    """
    一、输出 FPS 必须等于输入视频真实 FPS：
      input_fps = cap.get(cv2.CAP_PROP_FPS)
    禁止用处理速度 / 写死 30 / 按 GPU 调 FPS。
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fps = float(input_fps)
    if fps <= 1e-3:
        raise ValueError(f"非法 input_fps={input_fps}")
    for fourcc_name in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        if writer.isOpened():
            print(
                f"[INFO] VideoWriter fourcc={fourcc_name} fps={fps:.4f} "
                f"(=input CAP_PROP_FPS) -> {path}"
            )
            return writer
        writer.release()
    raise RuntimeError(f"无法创建视频写出器: {path}")


def main() -> int:
    args = parse_args()
    setup_runtime_threads()

    device = select_device()
    use_half = bool(config.USE_FP16) and (not args.no_half) and device == "cuda"
    print(f"[INFO] device={device}  half(FP16)={use_half}")
    if device == "cuda":
        print(f"[INFO] GPU={torch.cuda.get_device_name(0)}")

    if not os.path.isfile(args.model):
        print(f"[ERROR] 找不到模型: {args.model}")
        return 1
    if not os.path.isfile(args.source):
        print(f"[ERROR] 找不到视频: {args.source}")
        return 1

    print(f"[INFO] 加载模型: {args.model}")
    model = YOLO(args.model)
    names = (
        model.names
        if isinstance(model.names, dict)
        else {i: n for i, n in enumerate(model.names)}
    )

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开视频: {args.source}")
        return 1

    # ----- 一、必须读取真实 FPS -----
    input_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if input_fps <= 1e-3:
        print("[WARN] CAP_PROP_FPS 无效，回退 25.0（仅当元数据缺失）")
        input_fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    delta_time = 1.0 / input_fps  # 速度计算用原视频帧间隔

    sync_camera_size_from_video(width, height)
    f_px = focal_length_px()
    print(
        f"[INFO] 输入视频: {width}x{height}  input_fps={input_fps:.4f}  frames≈{total}\n"
        f"[INFO] 相机: H={config.CAMERA_HEIGHT}m f_mm={config.FOCAL_LENGTH_MM} "
        f"sensor={config.SENSOR_WIDTH_MM}mm f_pixel={f_px:.2f} "
        f"cx={config.CX:.1f} cy={config.CY:.1f}\n"
        f"[INFO] DETECT_INTERVAL={args.detect_interval} imgsz={args.imgsz} "
        f"MIN_SPEED={config.MIN_SPEED_KMH}km/h"
    )

    tracker = ByteTrackerWrapper(frame_rate=input_fps, names=names)
    flow = OpticalFlowCompensator()
    speed_est = SpeedEstimator()
    trajectories: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=config.TRAJECTORY_LEN)
    )
    prev_boxes: Dict[int, Tuple[float, float, float, float]] = {}
    perf = PerfProfiler()

    raw_writer = open_video_writer(args.output, input_fps, width, height)
    writer: object
    if config.USE_ASYNC_WRITER:
        writer = AsyncVideoWriter(raw_writer)
        print("[INFO] 异步 VideoWriter 已启用")
    else:
        writer = raw_writer

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    csv_file = open(args.csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["time", "id", "class", "speed_kmh"])

    show_preview = bool(args.show or config.SHOW_PREVIEW)
    frame_idx = 0
    t_wall0 = time.time()
    fps_smooth = 0.0

    try:
        while True:
            t_read = time.perf_counter()
            ok, frame = cap.read()
            perf.add("read", time.perf_counter() - t_read)
            if not ok:
                break
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            loop_t0 = time.perf_counter()
            do_detect = (frame_idx % max(1, args.detect_interval)) == 0

            # ----- 七：跳帧 YOLO / ByteTrack -----
            t1 = time.perf_counter()
            if do_detect:
                boxes, confs, cls_ids = yolo_detect(
                    model, frame, device, args.imgsz, use_half
                )
                boxes, confs, cls_ids = filter_target_classes(
                    boxes, confs, cls_ids, names
                )
                perf.add("yolo", time.perf_counter() - t1)
                t2 = time.perf_counter()
                dets = detections_to_boxes(
                    boxes, confs, cls_ids, orig_shape=frame.shape[:2]
                )
                tracks = tracker.update(dets, frame)
                perf.add("track", time.perf_counter() - t2)
            else:
                perf.add("yolo", 0.0)
                t2 = time.perf_counter()
                tracks = tracker.predict_only(frame)
                perf.add("track", time.perf_counter() - t2)

            # ----- 五：光流 + Homography（车辆 mask）-----
            # estimate_homography 内部含光流与 findHomography；拆开计时不便，合并记入
            t3 = time.perf_counter()
            vehicle_boxes = [t.box for t in tracks]
            H = flow.estimate_homography(frame, vehicle_boxes=vehicle_boxes)
            of_dt = time.perf_counter() - t3
            # 粗分：光流占大部分，Homography 很快
            perf.add("optical_flow", of_dt * 0.85)
            perf.add("homography", of_dt * 0.15)

            # ----- 二~四：补偿 + 速度 -----
            t4 = time.perf_counter()
            speed_map: Dict[int, float] = {}
            for t in tracks:
                if t.track_id in prev_boxes:
                    dx, dy = flow.compensate_box(prev_boxes[t.track_id], t.box, H=H)
                    sp = speed_est.update(t.track_id, dx, dy, delta_time)
                else:
                    sp = speed_est.get(t.track_id)
                speed_map[t.track_id] = sp
                csv_writer.writerow(
                    [
                        f"{frame_idx * delta_time:.2f}",
                        t.track_id,
                        t.cls_name,
                        f"{sp:.2f}",
                    ]
                )
            prev_boxes = {t.track_id: t.box for t in tracks}
            perf.add("speed", time.perf_counter() - t4)

            t5 = time.perf_counter()
            vis = draw_tracks(frame, tracks, speed_map, trajectories)
            elapsed = time.perf_counter() - loop_t0
            inst_fps = 1.0 / elapsed if elapsed > 1e-9 else 0.0
            fps_smooth = (
                inst_fps if frame_idx == 0 else (0.9 * fps_smooth + 0.1 * inst_fps)
            )
            info = (
                f"FPS:{fps_smooth:.1f}  out_fps={input_fps:.2f}  "
                f"device:{device}{'/FP16' if use_half else ''}  "
                f"detect:{'Y' if do_detect else '-'}"
            )
            cv2.putText(
                vis,
                info,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            perf.add("draw", time.perf_counter() - t5)

            t6 = time.perf_counter()
            writer.write(vis)
            perf.add("write", time.perf_counter() - t6)

            if show_preview:
                try:
                    cv2.imshow("vehicle_speed", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except Exception:
                    show_preview = False

            frame_idx += 1
            perf.tick_frame()
            if frame_idx % 50 == 0:
                print(
                    f"[INFO] frame={frame_idx}/{total or '?'}  "
                    f"procFPS≈{fps_smooth:.1f}  tracks={len(tracks)}"
                )

    finally:
        cap.release()
        if isinstance(writer, AsyncVideoWriter):
            writer.release()
        else:
            writer.release()
        csv_file.close()
        if show_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        perf.report()

    total_time = time.time() - t_wall0
    avg_fps = frame_idx / total_time if total_time > 0 else 0.0
    print(
        f"[DONE] frames={frame_idx} wall={total_time:.1f}s avgProcFPS={avg_fps:.2f}\n"
        f"[DONE] 输出视频写入 FPS={input_fps:.4f}（与输入一致）: {args.output}\n"
        f"[DONE] CSV: {args.csv}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
