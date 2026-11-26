# -*- coding: utf-8 -*-
"""
Lightweight, Zero-Dependency CNN Inference Engine for Keras .h5 models.
Directly loads weights from HDF5 files and executes forward pass with pure NumPy.
Compatible with standard TensorFlow/Keras Sequential CNN models.
"""

import h5py
import numpy as np
from PIL import Image

class WasteClassifier:
    """
    CNN predictor for 4 waste classes:
    0: carton
    1: glass
    2: metal
    3: plastic
    """
    CLASS_NAMES = ("carton", "glass", "metal", "plastic")

    def __init__(self, h5_path="classifier_second.h5"):
        self.h5_path = h5_path
        self._load_weights(h5_path)

    def _load_weights(self, path):
        with h5py.File(path, 'r') as f:
            # Conv layer 1: 32 filters, 3x3, input 3
            self.w_c1 = np.array(f['model_weights/conv2d/sequential/conv2d/kernel'], dtype=np.float32)
            self.b_c1 = np.array(f['model_weights/conv2d/sequential/conv2d/bias'], dtype=np.float32)

            # Conv layer 2: 64 filters, 3x3, input 32
            self.w_c2 = np.array(f['model_weights/conv2d_1/sequential/conv2d_1/kernel'], dtype=np.float32)
            self.b_c2 = np.array(f['model_weights/conv2d_1/sequential/conv2d_1/bias'], dtype=np.float32)

            # Conv layer 3: 128 filters, 3x3, input 64
            self.w_c3 = np.array(f['model_weights/conv2d_2/sequential/conv2d_2/kernel'], dtype=np.float32)
            self.b_c3 = np.array(f['model_weights/conv2d_2/sequential/conv2d_2/bias'], dtype=np.float32)

            # Dense layer 1: 64 units
            self.w_d1 = np.array(f['model_weights/dense/sequential/dense/kernel'], dtype=np.float32)
            self.b_d1 = np.array(f['model_weights/dense/sequential/dense/bias'], dtype=np.float32)

            # Dense layer 2 (output): 4 units
            self.w_d2 = np.array(f['model_weights/dense_1/sequential/dense_1/kernel'], dtype=np.float32)
            self.b_d2 = np.array(f['model_weights/dense_1/sequential/dense_1/bias'], dtype=np.float32)

    def _conv2d_same(self, x, kernel, bias):
        # Optimized 2D Convolution with same padding
        H, W, Cin = x.shape
        KH, KW, _, Cout = kernel.shape
        pad_h = KH // 2
        pad_w = KW // 2
        padded = np.pad(x, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='constant')

        out = np.zeros((H, W, Cout), dtype=np.float32)
        for i in range(H):
            for j in range(W):
                patch = padded[i:i+KH, j:j+KW, :]
                out[i, j, :] = np.tensordot(patch, kernel, axes=([0, 1, 2], [0, 1, 2])) + bias
        # ReLU activation
        return np.maximum(out, 0.0)

    def _maxpool2x2(self, x):
        H, W, C = x.shape
        return x.reshape(H // 2, 2, W // 2, 2, C).max(axis=(1, 3))

    def predict_array(self, img_array):
        """
        Run inference on normalized image array of shape (64, 64, 3) with values in [0, 1].
        Returns: (class_id, class_name, confidence, full_probabilities)
        """
        if img_array.ndim == 4:
            x = img_array[0]
        else:
            x = img_array

        # Conv1 + MaxPool
        x = self._conv2d_same(x, self.w_c1, self.b_c1)
        x = self._maxpool2x2(x)

        # Conv2 + MaxPool
        x = self._conv2d_same(x, self.w_c2, self.b_c2)
        x = self._maxpool2x2(x)

        # Conv3 + MaxPool
        x = self._conv2d_same(x, self.w_c3, self.b_c3)
        x = self._maxpool2x2(x)

        # Flatten
        x = x.flatten()

        # Dense 1 (ReLU)
        x = np.maximum(np.dot(x, self.w_d1) + self.b_d1, 0.0)

        # Dense 2 (Softmax)
        logits = np.dot(x, self.w_d2) + self.b_d2
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        class_id = int(np.argmax(probs))
        class_name = self.CLASS_NAMES[class_id]
        confidence = float(probs[class_id])

        return class_id, class_name, confidence, probs

    def predict_image(self, img_pil_or_np):
        """
        Accepts PIL Image or numpy array, resizes to (64, 64), normalizes, and predicts.
        """
        if isinstance(img_pil_or_np, np.ndarray):
            pil_img = Image.fromarray(img_pil_or_np.astype(np.uint8))
        else:
            pil_img = img_pil_or_np

        pil_img = pil_img.resize((64, 64)).convert("RGB")
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        return self.predict_array(arr)
