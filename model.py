import base64

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)

_model = MobileNetV2(weights="imagenet")
_LAST_CONV_LAYER = "Conv_1"

_grad_model = tf.keras.models.Model(
    inputs=[_model.inputs],
    outputs=[_model.get_layer(_LAST_CONV_LAYER).output, _model.output],
)


def predict_and_gradcam(img_bgr: np.ndarray):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    x = np.expand_dims(img_resized, axis=0).astype(np.float32)
    x = preprocess_input(x)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = _grad_model(x)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    decoded = decode_predictions(predictions.numpy(), top=3)[0]
    results = [
        {"label": str(d[1]), "probability": float(d[2])}
        for d in decoded
    ]

    h, w = img_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_colored, 0.4, 0)

    ok, buf = cv2.imencode(".jpg", overlay)
    overlay_b64 = base64.b64encode(buf).decode()

    return results, overlay_b64

def warmup():
    """Прогревает модель, чтобы первый запрос не тормозил."""
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    predict_and_gradcam(dummy)