# nexarm-vision

King detection for Queens Kiss: board-camera geometry, Multi48 network, training, evaluation and capture tools

Ported from [marius788/BlackForestLabFluxAction3](https://github.com/marius788/BlackForestLabFluxAction3) (Marius Keck).

The package finds the black King on the chessboard in the fixed board ("scene") camera and turns the
detection into a 3D pose in the V3 world frame. It has no actuator or client imports; the only
first-party dependency besides `nexarm_contract` is `nexarm_sim` (camera profile and V3 measurements).

## What is inside

| Module | Content |
|---|---|
| `nexarm_vision.geometry` | V3 world frame, board grid, King heights, `SceneCamera` (OpenCV fisheye with the MuJoCo extrinsic), `calibrate` from an empty-board photo |
| `nexarm_vision.data` | `frames.jsonl` / `annotations.jsonl` manifests, split-leakage and provenance checks, image tensors |
| `nexarm_vision.models` | `KingNet` (tiny, multi48, dino, hrnet48 backbones), heatmap decoding, loss, `Predictor` |
| `nexarm_vision.inference` | image-only pose providers (neural, OpenCV, raw OpenCV) and the `Stability` time gate |
| `nexarm_vision.train`, `evaluate`, `pseudo` | training (one GPU per run), paired evaluation, pseudo-label selection |
| `nexarm_vision.real` | read-only frame extraction from LeRobot v3 recordings (decode by video PTS) |
| `nexarm_vision.annotate`, `dashboard` | Tk point editor (append-only revisions) and motor-free camera/video replay |
| `nexarm_vision.probe`, `grasp_check` | protocol checks on the guided Dec 17 session; diagnostic against the human grasp |
| `nexarm_vision.yolo` | optional Ultralytics adapter (extra `yolo`) |
| `nexarm_vision.scene_probe` | OpenCV contour/shaft sketch for the unmarked King (was `tools/qk_scene_probe.py`) |
| `nexarm_vision.king_measure` | simulator-free part of `tools/qk_king_measure.py` (camera fit, board mask, region/axis helpers) |
| `nexarm_vision.tools.*` | camera-only tools: `calibrate_board_camera`, `capture_king`, `capture_scene`, `extract_run_frames`, `fit_scene_camera`, `replay` |
| `nexarm_vision/configs/*.json` | fitted board-camera profiles (package data, `nexarm_vision.CONFIGS_DIR`) |

Not here, because they need the Queens Kiss RL environment: `vision/synthetic.py`, `handover.py`,
`pipeline_demo.py`, `live_trials.py` and the FK/`measure` part of `qk_king_measure` live in `nexarm_rl.qk`.

## Commands (run from the repo root)

```powershell
# train / evaluate (weights and datasets are not in git)
uv run python -m nexarm_vision.train outputs/vision/run1 <data dir> [<data dir> ...] --arch multi48
uv run python -m nexarm_vision.evaluate outputs/vision/eval <data dir> --weights <best.pt> --calibration packages/nexarm-vision/src/nexarm_vision/configs/<scene>.json

# labelling and replay (open Tk windows)
uv run python -m nexarm_vision.annotate outputs/real02/nexarm_queenskiss_v1 --split train --first-per-episode
uv run python -m nexarm_vision.dashboard <camera index | video | frame dir> --weights <best.pt>

# board camera (opens only the camera, never the motors)
uv run nexarm-vision-calibrate-board-camera            # empty board -> outputs/vision/scene_<date>_empty.json
uv run nexarm-vision-fit-scene-camera out.json frame.jpg
uv run nexarm-vision-capture-king --session king_notape_20261221
uv run python -m nexarm_vision.tools.capture_scene      # camera from configs/inference.yaml (robot.cameras.scene)
uv run python -m nexarm_vision.tools.replay             # latest session below outputs/qk_vision
uv run python -m nexarm_vision.scene_probe outputs/qk_vision/<session>
```

Outputs go to `outputs/...` relative to the current directory. Default board-camera calibration of the
capture tools: `nexarm_vision/configs/scene_20261221_1825_empty.json`.

## Data and weights

- Trained detector weights (`*.pt`) are not in git; pass them with `--weights`.
- The `dino` backbone needs `DINOV2_REPO` (local torch.hub clone); `hrnet48` uses timm weights.
- `yolo` needs `uv sync --extra yolo` (ultralytics); the import stays lazy.
- Cluster scripts for the SZTU GPU node are in `deploy/sztu/vision/` (run by humans only).

## Tests

```powershell
uv run pytest packages/nexarm-vision -q
```

No camera, GUI or network is opened; the camera-unavailable path is mocked.
