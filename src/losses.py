import tensorflow as tf
from tensorflow import keras


def dice_loss(y_true, y_pred, eps=1e-6):
    inter = tf.reduce_sum(y_true * y_pred)
    denom = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return 1 - (2*inter + eps)/(denom + eps)


def bce_dice(y_true, y_pred):
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def cosine_loss(norm_gt, norm_pred, mask, eps=1e-6):
    mask = tf.cast(mask > 0.5, tf.float32)
    cos = tf.reduce_sum(norm_gt * norm_pred, axis=-1)
    ang = 1.0 - cos
    ang = ang * mask
    denom = tf.reduce_sum(mask) + eps
    return tf.reduce_sum(ang) / denom


def normal_smoothness_loss(norm_pred, mask):
    mask = tf.cast(mask > 0.5, tf.float32)
    dx = norm_pred[:, :, 1:, :] - norm_pred[:, :, :-1, :]
    dy = norm_pred[:, 1:, :, :] - norm_pred[:, :-1, :, :]
    mx = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    my = mask[:, 1:, :, :] * mask[:, :-1, :, :]
    return tf.reduce_mean(tf.abs(dx) * mx) + tf.reduce_mean(tf.abs(dy) * my)