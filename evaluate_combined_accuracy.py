"""Evaluate the selected species models on independent, class-folder test sets.

Reports a partial score when a species has no test split and never labels that
partial score as the complete four-species system result.
"""
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator


ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SPECIES = [
    {
        "name": "Dog",
        "model": "models/furvision_model_improved.keras",
        "fallback": "models/furvision_model.h5",
        "test": "dataset/test",
        "classes": ["Invalid", "Healthy", "Mange", "Ringworm", "Skin Tumor", "Ticks"],
    },
    {
        "name": "Cat",
        "model": "models/cat_skin_five_class_expanded_candidate.keras",
        "test": "data/cat_five_class_expanded_split/test",
        "classes": ["Healthy", "Dermatitis", "Flea allergy", "Ringworm", "Scabies"],
    },
    {
        "name": "Cattle",
        "model": "models/cattle_skin_model.keras",
        "test": "data/cattle_skin_split/test",
        "classes": ["Healthy", "Foot-and-mouth", "Lumpy skin"],
    },
    {
        "name": "Bird",
        "model": "models/bird_disease_model.keras",
        "test": "data/bird_disease_split/test",
        "classes": ["Healthy", "Coccidiosis", "Newcastle disease", "Salmonellosis"],
    },
]


def evaluate(species):
    test_dir = ROOT / species["test"]
    model_path = ROOT / species["model"]
    if not model_path.is_file() and species.get("fallback"):
        fallback = ROOT / species["fallback"]
        if fallback.is_file():
            model_path = fallback
    if not test_dir.is_dir():
        return None, f"No test directory at {species['test']}"
    if not model_path.is_file():
        return None, f"No model file at {model_path.relative_to(ROOT)}"

    generator = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_directory(
        str(test_dir),
        classes=species["classes"],
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=False,
    )
    if generator.samples == 0:
        return None, "Test directory contains no readable images"

    model = tf.keras.models.load_model(model_path, compile=False)
    if int(model.output_shape[-1]) != len(species["classes"]):
        return None, (
            f"Class mismatch: expected {len(species['classes'])} outputs, "
            f"found {model.output_shape[-1]}"
        )
    scores = model.predict(generator, verbose=0)
    truth = generator.classes.astype(np.int64)
    predicted = np.argmax(scores, axis=1)
    correct = int(np.sum(truth == predicted))
    detail = classification_report(
        truth,
        predicted,
        labels=list(range(len(species["classes"]))),
        target_names=species["classes"],
        zero_division=0,
        digits=4,
    )
    result = {
        "name": species["name"],
        "correct": correct,
        "total": len(truth),
        "accuracy": correct / len(truth),
        "detail": detail,
        "model": model_path.relative_to(ROOT).as_posix(),
        "test": species["test"],
    }
    del model, scores, generator
    tf.keras.backend.clear_session()
    return result, None


def main():
    results = []
    missing = []
    for species in SPECIES:
        try:
            result, reason = evaluate(species)
        except Exception as exc:
            result, reason = None, f"Evaluation error: {type(exc).__name__}: {exc}"
        if result:
            results.append(result)
            print(f"{result['name']}: {result['accuracy']:.2%} ({result['correct']}/{result['total']})")
        else:
            missing.append((species["name"], reason))
            print(f"{species['name']}: not evaluated — {reason}")

    expected = len(SPECIES)
    tested = len(results)
    if results:
        total_correct = sum(item["correct"] for item in results)
        total_images = sum(item["total"] for item in results)
        pooled = total_correct / total_images
        equal_species = sum(item["accuracy"] for item in results) / tested
    else:
        total_correct = total_images = 0
        pooled = equal_species = 0.0

    status = "COMPLETE FOUR-SPECIES HELD-OUT RESULT" if tested == expected else (
        f"PARTIAL RESULT — {tested} of {expected} species evaluated; "
        "this is not the complete SmartVet system accuracy."
    )
    lines = [
        "SmartVet combined image-system evaluation",
        "=" * 42,
        status,
        "",
        "Pooled accuracy: correct predictions / all evaluated held-out images.",
        "Equal-species mean is included so each evaluated species contributes equally.",
        "These metrics describe only the listed dataset splits and do not establish clinical accuracy.",
        "",
        f"Pooled accuracy: {pooled:.4%} ({total_correct}/{total_images})" if total_images else "Pooled accuracy: unavailable (no species evaluated)",
        f"Equal-species mean accuracy: {equal_species:.4%}" if tested else "Equal-species mean accuracy: unavailable",
        f"Species evaluated: {tested}/{expected}",
        "",
    ]
    for item in results:
        lines.extend([
            f"{item['name']}: {item['accuracy']:.4%} ({item['correct']}/{item['total']})",
            f"  Model: {item['model']}",
            f"  Test split: {item['test']}",
            item["detail"],
            "",
        ])
    if missing:
        lines.append("Not evaluated:")
        lines.extend(f"- {name}: {reason}" for name, reason in missing)
        lines.append("")
    lines.extend([
        "Protocol note: use an untouched test set, split by animal/source where possible. Do not reuse training or validation images.",
        "Clinical note: a veterinarian must review category definitions, safety guidance, and representative errors before clinical use.",
    ])
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    report_file = report_dir / "combined_species_accuracy.txt"
    report_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{status}\nSaved report: {report_file}")


if __name__ == "__main__":
    main()
