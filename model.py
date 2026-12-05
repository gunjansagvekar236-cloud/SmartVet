import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
from PIL import Image

class FurVisionModel:
    def __init__(self):
        self.model = None
        self._gradcam_parts = None
        self.img_size = (224, 224)
        self.class_names = ['Healthy', 'Mange', 'Ringworm', 'Skin Tumor', 'Ticks']
        self.disease_info = {
            'Invalid': {
                'description': 'This image does not appear to be a usable dog skin photo.',
                'symptoms': 'No condition was classified.',
                'treatment': 'Take a clear, well-lit close-up of the dog’s skin and try again.',
                'prevention': 'This result is a photo check only; contact a veterinarian for concerns.'
            },
            'Healthy': {
                'description': 'Your dog appears to be healthy! No signs of skin diseases detected.',
                'symptoms': 'Normal skin, no visible issues',
                'treatment': 'Regular grooming and checkups',
                'prevention': 'Maintain proper hygiene and regular vet visits'
            },
            'Mange': {
                'description': 'Mange is a skin disease caused by microscopic mites that live on or in the skin.',
                'symptoms': 'Intense itching, hair loss, redness, sores, scabs',
                'treatment': 'Medicated baths, topical medications, oral medications prescribed by veterinarian',
                'prevention': 'Regular grooming, avoid contact with infected animals'
            },
            'Ringworm': {
                'description': 'Ringworm is a fungal infection that affects the skin, hair, or nails.',
                'symptoms': 'Circular hair loss, scaly skin, redness, itching',
                'treatment': 'Antifungal medications, medicated shampoos, environmental cleaning',
                'prevention': 'Maintain cleanliness, isolate infected animals'
            },
            'Skin Tumor': {
                'description': 'Skin tumors are abnormal growths on the skin that can be benign or malignant.',
                'symptoms': 'Lumps, bumps, sores that dont heal, changes in size/color of growths',
                'treatment': 'Surgical removal, chemotherapy, radiation therapy (consult veterinarian)',
                'prevention': 'Regular skin checks, sun protection for light-colored dogs'
            },
            'Ticks': {
                'description': 'Ticks are external parasites that feed on blood and can transmit diseases.',
                'symptoms': 'Visible ticks, scratching, skin irritation, anemia in severe cases',
                'treatment': 'Tick removal, topical treatments, oral medications, environmental control',
                'prevention': 'Regular tick prevention products, avoid tick-infested areas'
            }
        }
    
    def build_model(self):
        """Build the CNN model"""
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        base_model.trainable = False
        
        model = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(5, activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            loss=tf.keras.losses.CategoricalCrossentropy(),
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def preprocess_image(self, image_path):
        """Preprocess the image for prediction"""
        try:
            # Read and preprocess image
            image = Image.open(image_path)
            image = image.convert('RGB')
            image = image.resize(self.img_size)
            
            # Convert to array and normalize
            image_array = np.array(image) / 255.0
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def predict_disease(self, image_path):
        """Predict the skin disease from image"""
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path)
            
            if processed_image is None:
                return None, "Error processing image"
            
            # Make prediction
            predictions = self.model.predict(processed_image)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            predicted_class = self.class_names[predicted_class_idx]
            
            return predicted_class, confidence
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None, str(e)

    def predict_all(self, image_path):
        """Return the top prediction and every class score for transparent review."""
        image = self.preprocess_image(image_path)
        if image is None:
            raise ValueError("Could not read this image. Please try another photo.")
        scores = self.model.predict(image, verbose=0)[0]
        order = np.argsort(scores)[::-1]
        return (
            self.class_names[int(order[0])],
            float(scores[order[0]]),
            [{"name": self.class_names[int(i)], "score": float(scores[i])} for i in order],
        )

    def generate_gradcam(self, image_path, output_path):
        """Save a Grad-CAM overlay showing image regions influencing the top class."""
        if self.model is None:
            raise RuntimeError("The prediction model is not loaded.")
        base_model = next(
            layer for layer in self.model.layers
            if isinstance(layer, tf.keras.Model)
            and any(inner.name == "out_relu" for inner in layer.layers)
        )
        base_index = self.model.layers.index(base_model)
        if self._gradcam_parts is None:
            target_layer = base_model.get_layer("out_relu")
            self._gradcam_parts = tf.keras.Model(
                base_model.input, [target_layer.output, base_model.output]
            )

        image = self.preprocess_image(image_path)
        if image is None:
            raise ValueError("Could not read this image for the heatmap.")
        image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_output, features = self._gradcam_parts(image_tensor, training=False)
            x = features
            for layer in self.model.layers[base_index + 1:]:
                x = layer(x, training=False) if isinstance(layer, tf.keras.layers.Dropout) else layer(x)
            class_index = tf.argmax(x[0])
            score = x[:, class_index]

        gradients = tape.gradient(score, conv_output)
        if gradients is None:
            raise RuntimeError("Could not calculate the Grad-CAM heatmap.")
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = tf.reduce_sum(weights * conv_output, axis=-1)[0]
        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
        heatmap = cv2.resize(heatmap.numpy(), self.img_size)
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)

        original = cv2.imread(image_path)
        if original is None:
            raise ValueError("Could not read this image for the heatmap.")
        original = cv2.resize(original, self.img_size)
        overlay = cv2.addWeighted(original, 0.58, heatmap, 0.42, 0)
        if not cv2.imwrite(output_path, overlay):
            raise RuntimeError("Could not save the Grad-CAM heatmap.")
        return output_path
    
    def get_disease_info(self, disease_name):
        """Get detailed information about the predicted disease"""
        return self.disease_info.get(disease_name, {
            'description': 'Information not available',
            'symptoms': 'Not available',
            'treatment': 'Not available',
            'prevention': 'Not available'
        })
    
    def load_model(self, model_path):
        """Load pre-trained model"""
        try:
            # First attempt: Try standard load_model with compile=False
            try:
                self.model = tf.keras.models.load_model(model_path, compile=False)
                self._gradcam_parts = None
                self.class_names = (
                    ['Invalid', 'Healthy', 'Mange', 'Ringworm', 'Skin Tumor', 'Ticks']
                    if self.model.output_shape[-1] == 6
                    else ['Healthy', 'Mange', 'Ringworm', 'Skin Tumor', 'Ticks']
                )
                return True
            except Exception as e:
                print(f"Standard load_model failed, trying weight loading: {e}")
            
            # Second attempt: Build from scratch and load weights by name
            # This is more robust against version-related configuration mismatches (e.g. axis=[3] vs axis=3)
            self.build_model()
            self.model.load_weights(model_path, by_name=True, skip_mismatch=True)
            print("Model weights loaded successfully after building architecture!")
            return True
            
        except Exception as e:
            print(f"Critical error loading model from {model_path}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    
