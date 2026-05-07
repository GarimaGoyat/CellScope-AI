import tensorflow as tf
import sys

print("TensorFlow version:", tf.__version__)

try:
    model = tf.keras.models.load_model('malaria_cnn_final.h5')
    print("Loaded natively without custom objects.")
    sys.exit(0)
except Exception as e:
    print("Native load failed:", e)

print("Trying with CustomDense...")
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(**kwargs)

class CustomConv2D(tf.keras.layers.Conv2D):
    def __init__(self, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(**kwargs)

class CustomMaxPooling2D(tf.keras.layers.MaxPooling2D):
    def __init__(self, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(**kwargs)

try:
    model = tf.keras.models.load_model(
        'malaria_cnn_final.h5', 
        custom_objects={
            'Dense': CustomDense, 
            'Conv2D': CustomConv2D,
            'MaxPooling2D': CustomMaxPooling2D
        }
    )
    print("Loaded successfully with custom objects!")
except Exception as e:
    print("Custom objects load failed:", e)
