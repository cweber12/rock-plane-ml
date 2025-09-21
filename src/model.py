import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L


def decoder_block(x, skip, f):
    x = L.UpSampling2D()(x)
    if skip is not None:
        x = L.Concatenate()([x, skip])
    x = L.Conv2D(f, 3, padding='same')(x); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    x = L.Conv2D(f, 3, padding='same')(x); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    return x


def build_net(input_shape=(512,512,3), base=32):
    enc = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    skips = [enc.get_layer(n).output for n in [
        'block_1_expand_relu','block_3_expand_relu','block_6_expand_relu','block_13_expand_relu']]
    x = enc.get_layer('block_16_project').output


    d4 = decoder_block(x, skips[-1], base*8)
    d3 = decoder_block(d4, skips[-2], base*4)
    d2 = decoder_block(d3, skips[-3], base*2)
    d1 = decoder_block(d2, skips[-4], base)


    mask = L.Conv2D(1, 1, activation='sigmoid', name='mask')(d1)
    nraw = L.Conv2D(3, 1, activation='tanh')(d1)
    normal = L.Lambda(lambda v: tf.math.l2_normalize(v, axis=-1), name='normal')(nraw)


    return keras.Model(enc.input, [mask, normal])