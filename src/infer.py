import os, argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src.model import build_net
from src.utils.io import imread, imwrite
from src.utils.viz import overlay_mask, normals_to_rgb
from src.utils.geometry import dominant_normal_from_mask


parser = argparse.ArgumentParser()
parser.add_argument('--weights', type=str, required=True)
parser.add_argument('--image', type=str, required=True)
parser.add_argument('--out_dir', type=str, default='runs/infer')
parser.add_argument('--img_size', type=int, nargs=2, default=[512,512])
args = parser.parse_args()


os.makedirs(args.out_dir, exist_ok=True)


size = tuple(args.img_size)
net = build_net(input_shape=(size[0], size[1], 3))
mdl = keras.models.load_model(args.weights, compile=False)
net.set_weights(mdl.get_weights())


img = imread(args.image)
h, w = img.shape[:2]
img_resized = tf.image.resize(img, size)/255.0
img_resized = tf.cast(img_resized, tf.float32)[None,...]
mask_pred, normal_pred = net(img_resized, training=False)
mask = (mask_pred[0].numpy() > 0.5).astype(np.float32)
normals = normal_pred[0].numpy()


# resize back
mask_full = tf.image.resize(mask, (h,w), method='nearest').numpy()
normals_full = tf.image.resize(normals, (h,w)).numpy()


vis = overlay_mask(img, mask_full)
mean_n = dominant_normal_from_mask(normals_full, mask_full)
print('Dominant normal:', mean_n)


imwrite(os.path.join(args.out_dir, 'mask_overlay.png'), vis)
imwrite(os.path.join(args.out_dir, 'normals.png'), normals_to_rgb(normals_full))