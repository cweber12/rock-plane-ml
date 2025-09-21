from fastapi import APIRouter, UploadFile, File
import tempfile, os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src.model import build_net
from src.utils.io import imread
from src.utils.geometry import dominant_normal_from_mask


router = APIRouter(prefix='/api/plane', tags=['plane'])


SIZE = (512,512)
_weights = 'runs/exp1/best.keras'
_net = build_net(input_shape=(SIZE[0],SIZE[1],3))
_mdl = keras.models.load_model(_weights, compile=False)
_net.set_weights(_mdl.get_weights())


@router.post('/infer')
async def infer_plane(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    img = imread(path)
    os.unlink(path)
    h,w = img.shape[:2]
    x = tf.image.resize(img, SIZE)/255.0
    x = tf.cast(x, tf.float32)[None,...]
    m, n = _net(x, training=False)
    m = (m[0].numpy()>0.5).astype(np.float32)
    n = n[0].numpy()
    # back to full res for normal summary
    n_full = tf.image.resize(n, (h,w)).numpy()
    m_full = tf.image.resize(m, (h,w), method='nearest').numpy()
    dn = dominant_normal_from_mask(n_full, m_full).tolist()
    return {"dominant_normal": dn}