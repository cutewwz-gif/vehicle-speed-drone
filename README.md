# Vehicle Speed Estimation from Drone Video

Python pipeline for **vehicle detection, multi-object tracking, drone ego-motion compensation, and ground-speed estimation (km/h)** from UAV inspection videos.

## Features

- Ultralytics YOLO detection (`best.pt` or your own weights)
- ByteTrack multi-object tracking (stable IDs)
- Lucas–Kanade optical flow + RANSAC Homography for background / drone motion compensation
- Pinhole camera model: pixel displacement → meters → km/h (parameters in `config.py`)
- Skip-frame detection, optional FP16, async video writer, headless server support

## Project layout

```
vehicle_speed/
├── main.py              # Entry: video I/O, detect, track, flow, speed, export
├── config.py            # Camera & runtime parameters
├── tracker.py           # ByteTrack wrapper (Ultralytics)
├── optical_flow.py      # LK optical flow + Homography
├── speed.py             # Camera model & speed filtering
├── requirements.txt
├── README.md
├── NOTICE               # Third-party notices
└── LICENSE
```

Place your YOLO weights as `best.pt` and input video as `video.mp4` in this folder (or pass `--source` / `--model`).

## Install

```bash
python -m pip install -r requirements.txt
```

GPU: install a CUDA build of PyTorch from https://pytorch.org that matches your driver, then install the rest.

## Run

```bash
python main.py --source video.mp4 --model best.pt
```

Outputs:

- `result.mp4` — boxes, ID, class, speed (km/h), processing FPS overlay  
  (container FPS = input `CAP_PROP_FPS`)
- `speed.csv` — `time,id,class,speed_kmh`

Useful flags: `--detect-interval 5`, `--imgsz 640`, `--no-half`, `--max-frames N`.

Tune `CAMERA_HEIGHT`, `FOCAL_LENGTH_MM`, `SENSOR_WIDTH_MM` in `config.py` for your drone / camera.

## Open-source acknowledgements

This project **depends on and builds upon** the following open-source projects. Please respect their licenses when you use or redistribute this code.

| Component | Project | License (typical) | Role in this repo |
|-----------|---------|-------------------|-------------------|
| YOLO & tracker API | [Ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | Detection; BYTETracker integration |
| ByteTrack algorithm | [ByteTrack](https://github.com/ifzhang/ByteTrack) (Zhang et al.) | MIT | Multi-object tracking idea / paper |
| Computer vision | [OpenCV](https://opencv.org/) | Apache-2.0 | Video I/O, LK flow, Homography, drawing |
| Deep learning | [PyTorch](https://pytorch.org/) | BSD-style | CUDA / CPU inference backend |
| Numerics | [NumPy](https://numpy.org/) | BSD | Arrays |
| Assignment (via Ultralytics deps) | [lapx](https://github.com/rathaROG/lapx) / LAP | BSD-ish | Tracking association |
| Kalman helpers (dep) | [filterpy](https://github.com/rlabbe/filterpy) | MIT | Filtering utilities |

**Important — Ultralytics AGPL-3.0:** If you distribute a modified version of this project that includes or links Ultralytics in a way that AGPL applies, you may be required to release your corresponding source under AGPL-compatible terms. Review [Ultralytics licensing](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for your use case (including commercial options).

### Papers (please cite if you use the methods)

```bibtex
@article{ultralytics2023yolo,
  title={Ultralytics YOLO},
  author={Jocher, Glenn and others},
  year={2023},
  url={https://github.com/ultralytics/ultralytics}
}

@inproceedings{zhang2022bytetrack,
  title={ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author={Zhang, Yifu and others},
  booktitle={ECCV},
  year={2022}
}
```

Optical flow uses OpenCV’s pyramidal Lucas–Kanade (`calcOpticalFlowPyrLK`) and RANSAC Homography (`findHomography`), classical methods widely documented in the computer-vision literature.

See `NOTICE` for a short attribution file suitable for redistribution.

## License

Application code in this repository is released under the **MIT License** (see `LICENSE`), **except** that third-party packages remain under their own licenses (notably Ultralytics **AGPL-3.0**). Your YOLO weight file (`best.pt`) is **not** included; train or supply your own weights and comply with any dataset licenses.

## Disclaimer

Speed estimates depend on correct camera height, focal length, and sensor size. Results are for research / inspection assistance, not certified metrology.
