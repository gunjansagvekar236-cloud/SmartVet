"""Independent bird disease image model for the multi-species scan page."""
from cattle_model import CattleSkinModel


class BirdDiseaseModel(CattleSkinModel):
    CLASS_NAMES = ["Healthy", "Coccidiosis", "Newcastle disease", "Salmonellosis"]

    CLASS_INFO = {
        "Healthy": {
            "description": "The model matched this photo to its Healthy bird image category.",
            "next_step": "A photo result cannot rule out disease. Contact an avian veterinarian if the bird seems unwell.",
        },
        "Coccidiosis": {
            "description": "The model matched this photo to its Coccidiosis image category.",
            "next_step": "This is an experimental image-screening result. Consult an avian veterinarian for diagnosis and care.",
        },
        "Newcastle disease": {
            "description": "The model matched this photo to its Newcastle disease image category.",
            "next_step": "This is an experimental image-screening result. Contact an avian veterinarian promptly for concerns.",
        },
        "Salmonellosis": {
            "description": "The model matched this photo to its Salmonellosis image category.",
            "next_step": "This is an experimental image-screening result. Consult an avian veterinarian for diagnosis and care.",
        },
    }
