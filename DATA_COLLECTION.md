# Adding Invalid image examples

SmartVet's dog model recognizes Healthy, Mange, Ringworm, Skin Tumor, Ticks, and Invalid. Invalid-photo detection can still fail, especially for scenes that differ from its training examples. Add diverse, correctly labeled images and evaluate them on separate held-out photos before relying on this behavior.

Create these folders and put real image files in them:

```text
dataset/train/Invalid/
dataset/valid/Invalid/
```

Add varied non-dog-skin images to `train/Invalid`: human hands and skin, faces, objects, other animals, unrelated scenes, screenshots, and blurry or unusable photos. Vary people, backgrounds, lighting, and camera distance. Use at least 100 training images for the trainer to run; 500 or more are recommended.

Put different, independently collected examples in `valid/Invalid` to check rejection on unseen photos. The trainer requires at least 30; aim for 100 or more. Do not copy, augment, or near-duplicate validation photos into the training folder.

The training script creates augmented views in memory from training photos only. This can help the model handle rotation, framing, and lighting changes, but it does not add new independent scenes or teach rejection of hands without real Invalid examples.

After adding the data, run from the project folder:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

The script will compare candidate models by macro-F1 and print per-class precision, recall, and F1. It saves a six-class candidate only after training completes. Restart FurVision to load it.
