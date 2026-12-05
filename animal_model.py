"""Species-aware similar-case model for the all-animal symptom page.

This deliberately reports dataset matches rather than calibrated diagnosis
probabilities because the supplied CSV is small and has many rare labels.
"""
import csv
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class AnimalConditionModel:
    CATEGORICAL = [
        "Animal_Type", "Breed", "Gender", "Symptom_1", "Symptom_2",
        "Symptom_3", "Symptom_4", "Duration", "Appetite_Loss", "Vomiting",
        "Diarrhea", "Coughing", "Labored_Breathing", "Lameness",
        "Skin_Lesions", "Nasal_Discharge", "Eye_Discharge",
    ]
    NUMERIC = ["Age", "Weight", "Body_Temperature", "Heart_Rate"]
    FLAGS = [
        "Appetite_Loss", "Vomiting", "Diarrhea", "Coughing",
        "Labored_Breathing", "Lameness", "Skin_Lesions",
        "Nasal_Discharge", "Eye_Discharge",
    ]
    SYMPTOM_SLOTS = ["Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4"]
    REQUIRED = CATEGORICAL + NUMERIC

    def __init__(self, csv_path, neighbors=7):
        self.csv_path = Path(csv_path)
        self.neighbor_count = neighbors
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            columns = reader.fieldnames or []
            raw_rows = list(reader)
        missing = sorted(set(self.REQUIRED + ["Disease_Prediction"]) - set(columns))
        if missing:
            raise ValueError(f"The animal dataset is missing columns: {', '.join(missing)}")

        self.rows = []
        for raw in raw_rows:
            row = {column: (raw.get(column) or "").strip() for column in self.CATEGORICAL}
            row["Disease_Prediction"] = (raw.get("Disease_Prediction") or "").strip()
            if not row["Disease_Prediction"]:
                continue
            for column in self.NUMERIC:
                raw_value = raw.get(column) or ""
                if column == "Body_Temperature":
                    found = re.search(r"[-+]?\d*\.?\d+", raw_value)
                    raw_value = found.group(0) if found else ""
                try:
                    row[column] = float(raw_value)
                except (TypeError, ValueError):
                    row[column] = None
            self.rows.append(row)
        if not self.rows:
            raise ValueError("The animal dataset does not contain labeled rows.")

        for column in self.CATEGORICAL:
            for row in self.rows:
                if not row[column]:
                    row[column] = "No"
        self.numeric_medians = {}
        for column in self.NUMERIC:
            observed = [row[column] for row in self.rows if row[column] is not None]
            median = float(np.median(observed)) if observed else 0.0
            self.numeric_medians[column] = median
            for row in self.rows:
                if row[column] is None:
                    row[column] = median

        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.scaler = StandardScaler()
        categories = self.encoder.fit_transform([[row[c] for c in self.CATEGORICAL] for row in self.rows])
        numbers = csr_matrix(self.scaler.fit_transform([[row[c] for c in self.NUMERIC] for row in self.rows]))
        self.matrix = hstack((categories * 0.7, numbers * 0.3), format="csr")
        self.animals = sorted({row["Animal_Type"] for row in self.rows})
        self.disease_count = len({row["Disease_Prediction"] for row in self.rows})

    def form_options(self):
        breeds = {
            animal: sorted({row["Breed"] for row in self.rows if row["Animal_Type"] == animal and row["Breed"]})
            for animal in self.animals
        }
        symptom_values = {
            row[column] for row in self.rows for column in self.SYMPTOM_SLOTS if row[column]
        }
        symptoms = sorted(value for value in symptom_values if value.lower() not in {"no", "none", "n/a"})
        durations = sorted({row["Duration"] for row in self.rows if row["Duration"]})
        return {
            "animals": self.animals,
            "breeds_by_animal": breeds,
            "symptoms": symptoms,
            "durations": durations,
            "flags": self.FLAGS,
            "row_count": len(self.rows),
            "disease_count": self.disease_count,
        }

    @staticmethod
    def _number(values, key, label, minimum, maximum):
        try:
            value = float(values.get(key, ""))
        except (TypeError, ValueError):
            raise ValueError(f"Enter a valid number for {label}.")
        if not minimum <= value <= maximum:
            raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
        return value

    def predict_similar(self, values):
        animal = str(values.get("Animal_Type", "")).strip()
        if animal not in self.animals:
            raise ValueError("Choose an animal type from the list.")

        breed_choice = str(values.get("Breed", "unknown")).strip()
        if breed_choice == "unknown":
            breed = "Unknown/Not listed"
        elif "::" in breed_choice:
            breed_animal, breed = breed_choice.split("::", 1)
            if breed_animal != animal:
                raise ValueError("Choose a breed from the selected animal type.")
        else:
            raise ValueError("Choose a breed from the list or select Unknown / not listed.")

        query = {
            "Animal_Type": animal,
            "Breed": breed,
            "Age": self._number(values, "Age", "Age", 0, 100),
            "Gender": str(values.get("Gender", "")).strip(),
            "Weight": self._number(values, "Weight", "Weight", 0.05, 5000),
            "Duration": str(values.get("Duration", "")).strip(),
            "Appetite_Loss": str(values.get("Appetite_Loss", "No")).strip(),
            "Vomiting": str(values.get("Vomiting", "No")).strip(),
            "Diarrhea": str(values.get("Diarrhea", "No")).strip(),
            "Coughing": str(values.get("Coughing", "No")).strip(),
            "Labored_Breathing": str(values.get("Labored_Breathing", "No")).strip(),
            "Lameness": str(values.get("Lameness", "No")).strip(),
            "Skin_Lesions": str(values.get("Skin_Lesions", "No")).strip(),
            "Nasal_Discharge": str(values.get("Nasal_Discharge", "No")).strip(),
            "Eye_Discharge": str(values.get("Eye_Discharge", "No")).strip(),
            "Body_Temperature": self._number(values, "Body_Temperature", "Body temperature", 25, 50),
            "Heart_Rate": self._number(values, "Heart_Rate", "Heart rate", 10, 600),
        }
        for column in self.SYMPTOM_SLOTS:
            query[column] = str(values.get(column, "No")).strip() or "No"
        for key in self.FLAGS:
            if query[key].lower() not in {"yes", "no"}:
                raise ValueError(f"Choose Yes or No for {key.replace('_', ' ')}.")

        categories = self.encoder.transform([[query[c] for c in self.CATEGORICAL]])
        numbers = csr_matrix(self.scaler.transform([[query[c] for c in self.NUMERIC]]))
        query_vector = hstack((categories * 0.7, numbers * 0.3), format="csr")

        # A cow's case should never be a neighbor for a dog, even when some signs match.
        candidates = np.asarray([i for i, row in enumerate(self.rows) if row["Animal_Type"] == animal])
        if not len(candidates):
            raise ValueError("There are no matching animal records in the dataset yet.")
        similarities = cosine_similarity(self.matrix[candidates], query_vector).reshape(-1)
        order = np.argsort(similarities)[::-1][: min(self.neighbor_count, len(candidates))]
        selected = candidates[order]

        # These relative shares summarize the nearest rows; they are not probabilities.
        grouped = {}
        similar_rows = []
        for index, similarity in zip(selected, similarities[order]):
            row = self.rows[int(index)]
            diagnosis = row["Disease_Prediction"]
            entry = grouped.setdefault(diagnosis, {"disease": diagnosis, "support": 0, "weight": 0.0})
            entry["support"] += 1
            entry["weight"] += max(float(similarity), 0.0)
            similar_rows.append({
                "disease": diagnosis,
                "breed": row["Breed"],
                "age": float(row["Age"]),
                "similarity": round(max(float(similarity), 0.0) * 100, 1),
            })

        total_weight = sum(item["weight"] for item in grouped.values()) or 1.0
        predictions = []
        for item in grouped.values():
            count = sum(
                row["Animal_Type"] == animal and row["Disease_Prediction"] == item["disease"]
                for row in self.rows
            )
            predictions.append({
                "disease": item["disease"],
                "relative_match": round(item["weight"] / total_weight * 100, 1),
                "nearest_records": item["support"],
                "dataset_examples": count,
            })
        predictions.sort(key=lambda item: (item["relative_match"], item["nearest_records"]), reverse=True)
        return {
            "animal": animal,
            "predictions": predictions[:3],
            "similar_rows": similar_rows,
            "species_examples": int(len(candidates)),
        }
