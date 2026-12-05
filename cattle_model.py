"""Cattle lesion image model used by the species skin-scan page."""
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


class CattleSkinModel:
    CLASS_NAMES = ["Healthy", "Foot-and-mouth", "Lumpy skin"]
    IMAGE_SIZE = (224, 224)

    CLASS_INFO = {
        "Healthy": {
            "description": "The model matched this photo to its Healthy image category.",
            "next_step": "A photo result cannot rule out illness. Contact a veterinarian if the cow seems unwell.",
        },
        "Foot-and-mouth": {
            "description": "The model matched this photo to its Foot-and-mouth image category.",
            "next_step": "This is only an image-screening result. Seek veterinary advice promptly for suspected cases.",
        },
        "Lumpy skin": {
            "description": "The model matched this photo to its Lumpy skin image category.",
            "next_step": "This is only an image-screening result. Ask a veterinarian to assess concerning lesions.",
        },
    }

    def __init__(self):
        self.model = None
        self._gradcam_parts = None

    @staticmethod
    def _read_image(image_path):
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize(CattleSkinModel.IMAGE_SIZE)
            array = np.asarray(image, dtype=np.float32) / 255.0
        return np.expand_dims(array, axis=0)

    def load_model(self, model_path):
        try:
            model = tf.keras.models.load_model(model_path, compile=False)
            if int(model.output_shape[-1]) != len(self.CLASS_NAMES):
                raise ValueError(
                    f"Expected {len(self.CLASS_NAMES)} output classes; "
                    f"model has {model.output_shape[-1]}."
                )
            self.model = model
            self._gradcam_parts = None
            return True
        except Exception as exc:
            print(f"Could not load the cattle skin model: {exc}")
            return False

    def predict_all(self, image_path):
        if self.model is None:
            raise RuntimeError("The cattle skin model is not loaded yet.")
        image = self._read_image(image_path)
        scores = self.model.predict(image, verbose=0)[0]
        order = np.argsort(scores)[::-1]
        return (
            self.CLASS_NAMES[int(order[0])],
            float(scores[order[0]]),
            [{"name": self.CLASS_NAMES[int(i)], "score": float(scores[i])} for i in order],
        )

    def get_class_info(self, label):
        return self.CLASS_INFO.get(label, next(iter(self.CLASS_INFO.values())))

    def generate_gradcam(self, image_path, output_path):
        if self.model is None:
            raise RuntimeError("The cattle skin model is not loaded yet.")
        base_index = next(
            (i for i, layer in enumerate(self.model.layers)
             if isinstance(layer, tf.keras.Model)
             and any(inner.name == "out_relu" for inner in layer.layers)),
            None,
        )
        if base_index is None:
            raise RuntimeError("Could not find the CNN feature extractor for Grad-CAM.")
        base = self.model.layers[base_index]
        if self._gradcam_parts is None:
            target_layer = base.get_layer("out_relu")
            self._gradcam_parts = tf.keras.Model(
                base.input, [target_layer.output, base.output]
            )

        image = tf.convert_to_tensor(self._read_image(image_path), dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_output, features = self._gradcam_parts(image, training=False)
            output = features
            for layer in self.model.layers[base_index + 1:]:
                output = layer(output, training=False)
            class_index = tf.argmax(output[0])
            score = output[:, class_index]

        gradients = tape.gradient(score, conv_output)
        if gradients is None:
            raise RuntimeError("Could not calculate a cattle Grad-CAM heatmap.")
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = tf.maximum(tf.reduce_sum(weights * conv_output, axis=-1)[0], 0)
        heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
        heatmap = cv2.resize(heatmap.numpy(), self.IMAGE_SIZE)
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError("Could not read the uploaded photo for Grad-CAM.")
        original = cv2.resize(original, self.IMAGE_SIZE)
        overlay = cv2.addWeighted(original, 0.62, heatmap, 0.38, 0)
        if not cv2.imwrite(output_path, overlay):
            raise RuntimeError("Could not save the Grad-CAM heatmap.")
        return output_path
