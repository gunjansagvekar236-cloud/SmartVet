"""Prototype symptom fusion and safety routing for SmartVet.

The profiles below are starting heuristics for a student project. They have
not been clinically validated and must not be used as diagnostic probabilities.
"""

QUESTION_KEYS = ("q1", "q2", "q3", "q4")

# Each value estimates how likely a YES answer is for a label. The order is:
# systemic sign, multiple animals/spread, breathing or neurologic emergency,
# and rapid worsening. These are provisional weights, not clinical evidence.
SYMPTOM_PROFILES = {
    "dog": {
        "Healthy": (0.02, 0.01, 0.01, 0.01),
        "Invalid": (0.0, 0.0, 0.0, 0.0),
        "Mange": (0.05, 0.12, 0.02, 0.05),
        "Ringworm": (0.02, 0.20, 0.01, 0.03),
        "Skin Tumor": (0.08, 0.01, 0.02, 0.12),
        "Ticks": (0.15, 0.08, 0.08, 0.06),
    },
    "cat": {
        "Healthy": (0.02, 0.01, 0.01, 0.01),
        "Dermatitis": (0.03, 0.03, 0.01, 0.05),
        "Flea allergy": (0.02, 0.02, 0.01, 0.06),
        "Ringworm": (0.02, 0.20, 0.01, 0.03),
        "Scabies": (0.04, 0.14, 0.02, 0.05),
    },
    "cattle": {
        "Healthy": (0.02, 0.01, 0.01, 0.01),
        "Foot-and-mouth": (0.85, 0.90, 0.15, 0.75),
        "Lumpy skin": (0.80, 0.50, 0.10, 0.40),
    },
    "bird": {
        "Healthy": (0.02, 0.01, 0.01, 0.01),
        "Coccidiosis": (0.65, 0.30, 0.08, 0.40),
        "Newcastle disease": (0.60, 0.80, 0.95, 0.80),
        "Salmonellosis": (0.65, 0.65, 0.15, 0.55),
    },
}

BASE_RISK = {
    "dog": {"Healthy": 0.05, "Invalid": 0.0, "Mange": 0.30, "Ringworm": 0.30, "Skin Tumor": 0.45, "Ticks": 0.30},
    "cat": {"Healthy": 0.05, "Dermatitis": 0.25, "Flea allergy": 0.25, "Ringworm": 0.30, "Scabies": 0.30},
    "cattle": {"Healthy": 0.05, "Foot-and-mouth": 1.0, "Lumpy skin": 0.85},
    "bird": {"Healthy": 0.05, "Coccidiosis": 0.60, "Newcastle disease": 1.0, "Salmonellosis": 0.80},
}


def rank_top_three(species, image_scores, answers):
    """Re-rank the image model's top three using the requested late-fusion rule."""
    profiles = SYMPTOM_PROFILES.get(species, {})
    ranked = []
    for candidate in image_scores[:3]:
        name = candidate["name"]
        profile = profiles.get(name, (0.0, 0.0, 0.0, 0.0))
        matches = []
        for key, yes_likelihood in zip(QUESTION_KEYS, profile):
            matches.append(yes_likelihood if answers[key] else 1.0 - yes_likelihood)
        symptom_match = sum(matches) / len(matches)
        image_score = float(candidate["score"])
        final_score = (0.65 * image_score) + (0.35 * symptom_match)
        ranked.append({
            "name": name,
            "image_score": image_score,
            "symptom_match": symptom_match,
            "final_score": final_score,
        })
    ranked.sort(key=lambda item: item["final_score"], reverse=True)
    return ranked


def assess_urgency(species, top_disease, image_confidence, answers, image_invalid=False):
    """Calculate the provided urgency score plus conservative symptom overrides."""
    base_risk = BASE_RISK.get(species, {}).get(top_disease, 0.5)
    urgency_score = (
        (base_risk * 0.40)
        + (int(answers["q1"]) * 0.20)
        + (int(answers["q2"]) * 0.15)
        + (int(answers["q3"]) * 0.15)
        + (int(answers["q4"]) * 0.10)
    )

    high_risk_group = species in {"cattle", "bird"} and answers["q2"] and base_risk >= 0.80
    high_risk_symptoms = (
        (species == "cattle" and top_disease == "Foot-and-mouth" and any(answers.values()))
        or (species == "bird" and top_disease == "Newcastle disease" and (answers["q1"] or answers["q2"] or answers["q4"]))
    )
    if answers["q3"] or (answers["q1"] and answers["q4"]) or high_risk_group or high_risk_symptoms:
        tier = "red"
        reason = "A reported emergency sign or a high-risk livestock/flock label with compatible symptoms triggers urgent routing regardless of the image score. The image label is not a diagnosis."
    elif urgency_score >= 0.70:
        tier = "red"
        reason = "The combined disease-risk and symptom score is in the emergency range."
    elif image_invalid:
        tier = "yellow"
        reason = "The dog photo model marked this image Invalid, so it cannot provide a useful visual health assessment."
    elif base_risk >= 0.80:
        tier = "yellow"
        reason = "The provisional label-risk table places this category in the higher-risk group; the image label is not a diagnosis."
    elif urgency_score >= 0.40 or (image_confidence < 0.50 and any(answers.values())) or answers["q1"] or answers["q2"] or answers["q4"]:
        tier = "yellow"
        reason = "Symptoms, multiple affected animals, or an uncertain image result call for veterinary advice."
    else:
        tier = "green"
        reason = "No red-flag symptoms were reported and the provisional urgency score is low."

    if tier == "red":
        action = "Contact a veterinarian now; do not wait for more image scans."
        if species in {"cattle", "bird"} and (answers["q2"] or base_risk >= 0.80):
            action += " Keep affected animals at the premises if safe, limit contact between groups, and contact your local animal-health authority for movement and biosecurity instructions."
    elif image_invalid:
        action = "Retake the scan with a clear dog-skin photo. This result does not mean the dog is healthy; contact a veterinarian if you notice symptoms or the dog seems unwell."
    elif tier == "yellow":
        action = "Arrange veterinary advice within 24–48 hours. Keep the animal comfortable, monitor eating and drinking, and avoid sharing equipment if more than one animal is affected."
    else:
        action = "Monitor closely and note changes. Contact a veterinarian if signs persist or worsen; do not apply medicines without veterinary advice."

    return {
        "tier": tier,
        "score": urgency_score,
        "base_risk": base_risk,
        "reason": reason,
        "action": action,
        "is_provisional": True,
    }
