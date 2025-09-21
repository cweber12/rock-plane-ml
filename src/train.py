import os, yaml
import tensorflow as tf
from tensorflow import keras
from src.dataset import make_ds
from src.model import build_net
from src.losses import bce_dice, cosine_loss, normal_smoothness_loss


os.makedirs('runs', exist_ok=True)


class MultiTaskModel(keras.Model):
    def __init__(self, net, w_mask, w_norm, w_smooth):
        super().__init__()
        self.net = net
        self.w_mask, self.w_norm, self.w_smooth = w_mask, w_norm, w_smooth
        self.miou = keras.metrics.MeanIoU(num_classes=2, name='miou')
        self.loss_tracker = keras.metrics.Mean(name='loss')


    @property
    def metrics(self):
        return [self.loss_tracker, self.miou]


    def train_step(self, data):
        (x, (m_gt, n_gt)) = data
        with tf.GradientTape() as tape:
            m_pred, n_pred = self.net(x, training=True)
            loss_mask = bce_dice(m_gt, m_pred)
            loss_norm = cosine_loss(n_gt, n_pred, m_gt)
            loss_smooth = normal_smoothness_loss(n_pred, m_gt)
            loss = self.w_mask*loss_mask + self.w_norm*loss_norm + self.w_smooth*loss_smooth
        grads = tape.gradient(loss, self.net.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.net.trainable_weights))
        self.miou.update_state(tf.cast(m_gt>0.5, tf.int32), tf.cast(m_pred>0.5, tf.int32))
        self.loss_tracker.update_state(loss)
        return {m.name: m.result() for m in self.metrics}


    def test_step(self, data):
        (x, (m_gt, n_gt)) = data
        m_pred, n_pred = self.net(x, training=False)
        loss_mask = bce_dice(m_gt, m_pred)
        loss_norm = cosine_loss(n_gt, n_pred, m_gt)
        loss_smooth = normal_smoothness_loss(n_pred, m_gt)
        loss = self.w_mask*loss_mask + self.w_norm*loss_norm + self.w_smooth*loss_smooth
        self.miou.update_state(tf.cast(m_gt>0.5, tf.int32), tf.cast(m_pred>0.5, tf.int32))
        self.loss_tracker.update_state(loss)
        return {m.name: m.result() for m in self.metrics}


if __name__ == '__main__':
    with open('configs/default.yaml','r') as f:
        cfg = yaml.safe_load(f)


    tf.random.set_seed(cfg['seed'])
    size = tuple(cfg['img_size'])


    train_ds = make_ds(cfg['paths']['train_images'], cfg['paths']['train_masks'], cfg['paths'].get('train_normals'), size, cfg['batch'], shuffle=True)
    val_ds = make_ds(cfg['paths']['val_images'], cfg['paths']['val_masks'], cfg['paths'].get('val_normals'), size, cfg['batch'], shuffle=False)


    net = build_net(input_shape=(size[0], size[1], 3))
    mt = MultiTaskModel(net, cfg['weights']['mask'], cfg['weights']['normal'], cfg['weights']['smooth'])
    mt.compile(optimizer=keras.optimizers.Adam(cfg['lr']))


    ckpt = keras.callbacks.ModelCheckpoint(os.path.join(cfg['out_dir'], 'best.keras'), save_best_only=True, monitor='val_loss', mode='min')
    os.makedirs(cfg['out_dir'], exist_ok=True)


    mt.fit(train_ds, validation_data=val_ds, epochs=cfg['epochs'], callbacks=[ckpt, keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])