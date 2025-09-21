import os, glob
import tensorflow as tf


def _read_image(p, size):
    x = tf.io.read_file(p)
    x = tf.image.decode_image(x, channels=3, expand_animations=False)
    x = tf.image.resize(x, size)
    x = tf.cast(x, tf.float32) / 255.0
    return x


def _read_mask(p, size):
    m = tf.io.read_file(p)
    m = tf.image.decode_image(m, channels=1, expand_animations=False)
    m = tf.image.resize(m, size, method='nearest')
    m = tf.cast(m > 127, tf.float32)
    return m


def _read_normal_or_dummy(p, size):
    # If no normals, return zeros; loss will ignore by mask.
    if p is None:
        def zeros(_):
            return tf.zeros((*size, 3), tf.float32)
        return zeros(None)
    n = tf.io.read_file(p)
    # Support .npy/.npz via tf.numpy_function if you prefer; here assume RGB png with [-1,1] encoded to [0,255].
    n = tf.image.decode_image(n, channels=3, expand_animations=False)
    n = tf.image.resize(n, size, method='bilinear')
    n = tf.cast(n, tf.float32) / 127.5 - 1.0
    # L2 normalize per-pixel to be safe
    n = tf.math.l2_normalize(n, axis=-1)
    return n


def make_ds(img_dir, mask_dir, normal_dir, size, batch, shuffle=True):
    img_paths = sorted(glob.glob(os.path.join(img_dir, '*')))
    mask_paths = [os.path.join(mask_dir, os.path.basename(p).rsplit('.',1)[0] + '.png') for p in img_paths]
    if normal_dir and tf.io.gfile.exists(normal_dir):
        norm_paths = [os.path.join(normal_dir, os.path.basename(p).rsplit('.',1)[0] + '.png') for p in img_paths]
    else:
        norm_paths = [None]*len(img_paths)


    ds = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths, norm_paths))


    def _load(ip, mp, np_):
        x = _read_image(ip, size)
        m = _read_mask(mp, size)
        n = _read_normal_or_dummy(np_, size)
        return x, (m, n)


    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)


    # Simple augmentations
    def aug(x, y):
        m, n = y
        if tf.random.uniform(()) > 0.5:
            x = tf.image.flip_left_right(x)
            m = tf.image.flip_left_right(m)
            n = tf.image.flip_left_right(n)
        return x, (m, n)


    if shuffle:
        ds = ds.shuffle(512)
    ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds