"""Independent cat skin image model for the multi-species scan page."""
from cattle_model import CattleSkinModel


class CatSkinModel(CattleSkinModel):
    CLASS_NAMES = ["Healthy", "Dermatitis", "Flea allergy", "Ringworm", "Scabies"]

    CLASS_INFO = {
        "Healthy": {
            "description": "The model matched this photo to its Healthy cat image category.",
            "next_step": "A photo result cannot rule out illness. Contact a veterinarian if your cat seems unwell.",
        },
        "Dermatitis": {
            "description": "The experimental model matched this photo to its Dermatitis image category. Several conditions can cause similar skin changes.",
            "next_step": "Arrange veterinary advice to confirm the cause before starting treatment.",
        },
        "Flea allergy": {
            "description": "The experimental model matched this photo to its Flea allergy image category. A photo cannot confirm fleas or an allergy.",
            "next_step": "Ask a veterinarian to assess the cat and recommend safe parasite control if needed.",
        },
        "Ringworm": {
            "description": "The model matched this photo to its Ringworm image category.",
            "next_step": "Ringworm can spread between animals and people. Contact a veterinarian for diagnosis and guidance.",
        },
        "Scabies": {
            "description": "The model matched this photo to its Scabies image category.",
            "next_step": "This is experimental image screening. Ask a veterinarian to assess the skin and recommend care.",
        },
    }
