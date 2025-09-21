# Rock Plane ML Starter

Starter code for machine learning model to detect rock faces.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Data

Place images and binary masks under data/train|val/{images,masks}. Optionally place normal maps under data/normals/train|val as RGB PNGs with [-1,1] encoded to [0,255].

If you don't have normals yet, the loss will still run (normal loss uses the mask and provided normal arrays—start with dummy normals, then improve).

## Train

```bash
python -m src.train
```

Tune hyperparams in configs/default.yaml.

## Inference

```bash
python -m src.infer --weights runs/exp1/best.keras --image path/to/rock.jpg
```

Outputs to runs/infer/:

- mask_overlay.png – predicted planar region overlay.

- normals.png – predicted normals RGB.

- console prints dominant normal vector.

## Export (TFLite)

```bash
python scripts/export_tflite.py
```

## FastAPI (optional)

Mount api/route_plane.py in your app:

```bash
from fastapi import FastAPI
from api.route_plane import router as plane_router
app = FastAPI()
app.include_router(plane_router)
```

## Next steps

- Replace dummy normals with pseudo-labels via monocular depth, or COLMAP.

- Add confidence head and temporal smoothing if using video.

- Add RANSAC plane fit in 3D if you have depth + intrinsics.