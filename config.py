# -*- coding: utf-8 -*-
"""
config.py
对应要求「二、相机模型测速」+「四、静止过滤」+「六~九、性能优化」+「六、输入输出」

修改 CAMERA_HEIGHT / FOCAL_LENGTH_MM / SENSOR_WIDTH_MM 后，
速度会按新参数自动重算（speed.py 每次从本文件读取）。
"""

import os

# ======================
# 路径配置
# ======================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

_DEFAULT_VIDEO = os.path.join(BASE_DIR, "video.mp4")
_FALLBACK_VIDEO = os.path.join(
    os.path.dirname(BASE_DIR), "DJI_20260724170026_0001_V_record0.mp4"
)
VIDEO_PATH = _DEFAULT_VIDEO if os.path.isfile(_DEFAULT_VIDEO) else _FALLBACK_VIDEO

OUTPUT_VIDEO = os.path.join(BASE_DIR, "result.mp4")
OUTPUT_CSV = os.path.join(BASE_DIR, "speed.csv")


# ======================
# Camera Parameters（二、真实速度 — 通用相机模型）
# ======================

CAMERA_HEIGHT = 80.0
# 无人机高度，单位：m（用户可改；改后速度自动重算）

FOCAL_LENGTH_MM = 24.0
# 相机焦距，单位：mm（用户可改）

FOCAL_MULTIPLIER = 1.0
# 光学倍率

SENSOR_WIDTH_MM = 13.2
# 相机传感器宽度，单位：mm（用户可改）

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080
# 默认分辨率；启动时按实际视频覆盖

CX = IMAGE_WIDTH / 2
CY = IMAGE_HEIGHT / 2
# 光心；USE_CONFIG_PRINCIPAL_POINT=True 时强制使用

USE_CONFIG_PRINCIPAL_POINT = False

DRONE_SPEED = 3.0
# 无人机飞行速度 m/s（参考；背景运动由 Homography 补偿）


# ======================
# YOLO
# ======================

IMGSZ = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
TARGET_CLASSES = []

# FP16 半精度（CUDA 上加速，对应「七、GPU优化」）
USE_FP16 = True


# ======================
# ByteTrack
# ======================

TRACK_HIGH_THRESH = 0.5
TRACK_LOW_THRESH = 0.1
NEW_TRACK_THRESH = 0.6
TRACK_BUFFER = 30
MATCH_THRESH = 0.8


# ======================
# 检测跳帧（七、不要每帧 YOLO）
# ======================

DETECT_INTERVAL = 5
# 第 0 帧 YOLO；第 1~4 帧 ByteTrack 预测；第 5 帧再检测…


# ======================
# 光流 / Homography（五）
# ======================

OF_MAX_CORNERS = 200
# 角点数量不宜过多，保证实时（九、OpenCV优化）

OF_QUALITY_LEVEL = 0.01
OF_MIN_DISTANCE = 10
OF_BLOCK_SIZE = 7

OF_WIN_SIZE = (21, 21)
OF_MAX_LEVEL = 3

HOMOGRAPHY_RANSAC_THRESH = 3.0
MIN_INLIER_POINTS = 8

OF_SCALE = 0.0
# 0=自动缩放：4K→0.25，≥1600→0.5，否则 1.0

# 车辆 mask 外扩像素，避免车体角点进入背景估计
VEHICLE_MASK_MARGIN = 20


# ======================
# 速度平滑与静止过滤（四）
# ======================

SPEED_SMOOTH_WINDOW = 8
# 每个 ID 的滑动平均窗口

MIN_SPEED_KMH = 2.0
# 低于此速度视为静止 → 显示 0（解决停车仍显示 0.5~1）

MIN_PIXEL_DISPLACEMENT = 1.5
# 补偿后像素位移低于此阈值 → 视为静止


# ======================
# 性能 / 线程（六~八）
# ======================

CV2_NUM_THREADS = 8
# OpenCV 线程数（14 vCPU 服务器可设 6~10）

TORCH_NUM_THREADS = 4
# PyTorch CPU 线程；避免和 OpenCV 抢核把 GPU 饿死

PROFILE_EVERY_N_FRAMES = 30
# 每隔 N 帧打印各模块平均耗时

USE_ASYNC_WRITER = True
# 独立线程写视频，减轻主线程阻塞 GPU


# ======================
# 显示 / 输出
# ======================

DRAW_TRAJECTORY = True
TRAJECTORY_LEN = 30
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2
SHOW_PREVIEW = False
