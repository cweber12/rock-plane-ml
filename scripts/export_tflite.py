import tensorflow as tf
from tensorflow import keras
from src.model import build_net


WEIGHTS = 'runs/exp1/best.keras'
SIZE = (512,512)


net = build_net(input_shape=(SIZE[0],SIZE[1],3))
mdl = keras.models.load_model(WEIGHTS, compile=False)
net.set_weights(mdl.get_weights())


converter = tf.lite.TFLiteConverter.from_keras_model(net)
tflite = converter.convert()
open('runs/exp1/model.tflite','wb').write(tflite)
print('Wrote runs/exp1/model.tflite')