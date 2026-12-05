"""Plain-language, source-linked information shown beside scan results.

These notes explain model categories; they do not diagnose or prescribe treatment.
"""

_DOG_EMERGENCY = [
    'Trouble breathing, collapse, loss of consciousness, an ongoing seizure, severe bleeding, suspected poisoning, or severe pain.',
]
_FLOCK_EMERGENCY = [
    'Sudden deaths or a fast increase in sick birds, difficulty breathing, severe diarrhea, or loss of balance/twisting of the head or neck.',
]
_GENERAL = {
    'overview': 'The photo matched the model’s Healthy category. This only describes the image; it cannot rule out illness or problems that are not visible in the photo.',
    'precautions': ['Continue normal observation and routine veterinary care.', 'If a new change persists or the animal seems unwell, arrange a veterinary assessment.'],
    'urgent_signs': _DOG_EMERGENCY,
    'people_note': '',
    'sources': [{'label': 'Merck Veterinary Manual: Dog and cat emergencies', 'url': 'https://www.merckvetmanual.com/special-pet-topics/emergencies/evaluation-and-initial-treatment-of-dog-and-cat-emergencies'}],
}

SCAN_GUIDES = {
    ('dog', 'Healthy'): _GENERAL,
    ('dog', 'Invalid'): {
        'overview': 'The photo did not match a usable dog-skin category. This says nothing about whether the dog is healthy or unwell.',
        'precautions': ['Retake a clear, well-lit close-up of the skin, with the affected area in focus.', 'If the dog has concerning symptoms, contact a veterinarian instead of relying on another scan.'],
        'urgent_signs': _DOG_EMERGENCY,
        'people_note': '',
        'sources': [{'label': 'Merck Veterinary Manual: Dog and cat emergencies', 'url': 'https://www.merckvetmanual.com/special-pet-topics/emergencies/evaluation-and-initial-treatment-of-dog-and-cat-emergencies'}],
    },
    ('dog', 'Mange'): {
        'overview': 'Mange is a broad label for skin problems caused by mites. Several mite conditions can look similar, and this image model cannot identify the mite type.',
        'precautions': ['Arrange a veterinary check to confirm the cause and suitable care.', 'Until you have advice, avoid sharing brushes and bedding with other animals and wash your hands after handling affected skin.'],
        'urgent_signs': ['Severe itching, spreading sores, open wounds, marked weakness, or other animals developing similar signs.'],
        'people_note': 'Some mite conditions, including canine scabies, can temporarily affect people. The scan cannot tell which mite is involved; limit close skin contact and ask a veterinarian for precautions.',
        'sources': [{'label': 'Merck Veterinary Manual: Mange in dogs and cats', 'url': 'https://www.merckvetmanual.com/integumentary-system/mange/mange-in-dogs-and-cats'}],
    },
    ('dog', 'Ringworm'): {
        'overview': 'Ringworm is a fungal infection of skin or hair; it is not caused by a worm. Other skin problems can look similar, so a veterinarian may need to confirm it.',
        'precautions': ['Arrange veterinary advice and avoid sharing grooming tools or bedding until you have guidance.', 'If handling affected areas, wear gloves and long sleeves, then wash your hands.'],
        'urgent_signs': ['Lesions spreading quickly, multiple animals affected, open or painful sores, or the dog becoming weak or unwell.'],
        'people_note': 'Ringworm can spread between pets and people. Wear gloves and long sleeves when handling an affected pet, wash hands, and contact a healthcare professional if a person develops a rash.',
        'sources': [
            {'label': 'CDC: Ringworm prevention for pet owners', 'url': 'https://www.cdc.gov/ringworm/aboutemergingringworm/index.html'},
            {'label': 'Merck Veterinary Manual: Dermatophytosis in dogs and cats', 'url': 'https://www.merckvetmanual.com/integumentary-system/dermatophytosis/dermatophytosis-in-dogs-and-cats'},
        ],
    },
    ('dog', 'Skin Tumor'): {
        'overview': 'A skin growth may be benign or serious, and appearance alone cannot reliably tell which. A veterinarian may need to sample it to identify what it is.',
        'precautions': ['Book a veterinary assessment for a new or changing lump.', 'Note its size and when you first noticed it; do not cut, squeeze, or apply products to it.'],
        'urgent_signs': ['Rapid growth, bleeding, an open/ulcerated area, significant pain, or a growth affecting eating, seeing, walking, or breathing.'],
        'people_note': '',
        'sources': [{'label': 'Merck Veterinary Manual: Tumors of the skin in dogs', 'url': 'https://www.merckvetmanual.com/dog-owners/skin-disorders-of-dogs/tumors-of-the-skin-in-dogs'}],
    },
    ('dog', 'Ticks'): {
        'overview': 'Ticks are external parasites that attach to skin and feed on blood. Some ticks can carry infections, and pets can bring ticks into the home.',
        'precautions': ['Check the dog after time outdoors and talk with a veterinarian about locally suitable prevention.', 'Remove an attached tick promptly if you can do so safely; ask a veterinarian or clinic for help if unsure.'],
        'urgent_signs': ['Weakness, trouble breathing, collapse, many attached ticks, or a clear change in behavior or appetite after a tick bite.'],
        'people_note': 'Ticks found on a pet may also expose people. Check household members and wash hands after handling ticks; use veterinary advice for pet prevention products.',
        'sources': [{'label': 'CDC: Preventing ticks on pets', 'url': 'https://www.cdc.gov/ticks/prevention/preventing-ticks-on-pets.html'}],
    },
    ('cattle', 'Healthy'): {
        **_GENERAL,
        'urgent_signs': ['A sudden herd-wide change, inability to stand, breathing difficulty, severe distress, or mouth/foot blisters with fever or lameness.'],
        'sources': [],
    },
    ('cattle', 'Foot-and-mouth'): {
        'overview': 'Foot-and-mouth disease is a highly contagious viral disease of cattle and other cloven-hoofed animals. Several diseases can cause similar blisters; an image cannot confirm FMD and testing may be required.',
        'precautions': ['If there are mouth or foot blisters, fever, stringy drooling, or lameness, contact a local veterinarian and animal-health authority immediately.', 'Avoid moving animals between premises while you seek official instructions; follow local biosecurity directions.'],
        'urgent_signs': ['Mouth/foot blisters, sudden lameness, fever, heavy drooling, reduced eating or milk, or similar signs in multiple animals. Treat these signs as urgent even if the scan result differs.'],
        'people_note': 'People are rarely ill from FMD, but contaminated clothing or skin can mechanically carry virus between animals. Follow local animal-health authority instructions for clothing, footwear, and farm access.',
        'sources': [
            {'label': 'USDA APHIS: Foot-and-mouth disease alert', 'url': 'https://www.aphis.usda.gov/livestock-poultry-disease/cattle/foot-and-mouth'},
            {'label': 'USDA APHIS: FMD prevention and biosecurity', 'url': 'https://www.aphis.usda.gov/sites/default/files/cow-calf_industrymanual.pdf#page=60'},
        ],
    },
    ('cattle', 'Lumpy skin'): {
        'overview': 'Lumpy skin disease is a viral cattle disease that can cause fever and firm skin nodules. Other conditions may look similar, so veterinary assessment is needed.',
        'precautions': ['Contact a local veterinarian or animal-health service promptly, especially if more than one animal is affected.', 'Ask for movement and insect-control instructions before moving affected animals or applying products.'],
        'urgent_signs': ['Fever with firm skin nodules, eye/nose discharge, swelling, reduced eating or milk, or a growing number of affected cattle.'],
        'people_note': '',
        'sources': [{'label': 'FAO: Lumpy skin disease overview and signs', 'url': 'https://www.fao.org/fileadmin/user_upload/reu/europe/documents/TAD/LSD_poster_English.pdf'}],
    },
    ('bird', 'Healthy'): {
        **_GENERAL,
        'urgent_signs': _FLOCK_EMERGENCY,
        'sources': [{'label': 'USDA APHIS: How to spot sickness in birds', 'url': 'https://www.aphis.usda.gov/livestock-poultry-disease/avian/defend-the-flock/how-to-spot-sickness'}],
    },
    ('bird', 'Coccidiosis'): {
        'overview': 'Coccidiosis is an intestinal disease caused by microscopic parasites. It can range from mild signs to severe diarrhea, weight loss, and serious illness in a flock.',
        'precautions': ['Ask an avian or poultry veterinarian to assess sick birds; diagnosis may require testing.', 'Keep feed and water clean and bedding as dry as practical; do not start medication without veterinary guidance.'],
        'urgent_signs': ['Severe diarrhea, rapid weight loss, birds not eating/drinking, marked weakness, or deaths in the flock.'],
        'people_note': '',
        'sources': [{'label': 'Merck Veterinary Manual: Coccidiosis in poultry', 'url': 'https://www.merckvetmanual.com/poultry/coccidiosis-in-poultry/coccidiosis-in-poultry'}],
    },
    ('bird', 'Newcastle disease'): {
        'overview': 'Newcastle disease is a contagious viral disease of birds that can affect breathing, digestion, and the nervous system. An image model cannot confirm it.',
        'precautions': ['Contact an avian veterinarian and local animal-health authority immediately if suspicious signs appear.', 'Do not move or sell birds or share equipment while awaiting instructions; wash hands and use dedicated footwear/equipment around the flock.'],
        'urgent_signs': ['Sudden deaths, increasing illness across the flock, gasping, green watery diarrhea, tremors, or twisting of the head/neck.'],
        'people_note': 'Rarely, people who handle infected birds directly can develop mild eye irritation. Avoid bare-hand contact and follow veterinary or official protective-equipment advice.',
        'sources': [{'label': 'USDA APHIS: Virulent Newcastle disease', 'url': 'https://www.aphis.usda.gov/livestock-poultry-disease/avian/virulent-newcastle'}],
    },
    ('bird', 'Salmonellosis'): {
        'overview': 'Salmonellosis is an infection caused by Salmonella bacteria. Birds may carry Salmonella without looking ill, and image screening cannot confirm the infection.',
        'precautions': ['Wash hands with soap and water after handling birds, eggs, or their environment.', 'Keep bird equipment outside food-preparation areas; ask an avian veterinarian about sick birds and flock hygiene.'],
        'urgent_signs': ['Several birds becoming ill, severe weakness, diarrhea, or sudden deaths; contact an avian veterinarian promptly.'],
        'people_note': 'Salmonella can spread from poultry and their environment to people. Young children, older adults, and people with weakened immune systems are at higher risk; use careful hand hygiene and seek human healthcare advice for illness.',
        'sources': [{'label': 'CDC: Backyard poultry and health', 'url': 'https://www.cdc.gov/healthy-pets/about/backyard-poultry.html'}],
    },
}

# Cat model result guides. The model is experimental and the labels are not
# confirmed diagnoses; veterinary assessment is needed to establish the cause.
SCAN_GUIDES.update({
    ('cat', 'Healthy'): _GENERAL,
    ('cat', 'Dermatitis'): {
        'overview': 'Dermatitis means skin inflammation. It can have several causes, and this experimental photo result cannot identify the cause or confirm a diagnosis.',
        'precautions': ['Arrange veterinary advice if irritation persists or spreads.', 'Avoid applying human creams or medicines unless a veterinarian recommends them.'],
        'urgent_signs': ['Rapidly worsening sores, severe itching or pain, eye involvement, or the cat becoming weak or not eating.'],
        'people_note': '',
        'sources': [{'label': 'Merck Veterinary Manual: Diagnosing skin disease in small animals', 'url': 'https://www.merckvetmanual.com/integumentary-system/integumentary-system-introduction/diagnosis-of-skin-diseases-in-small-animals'}],
    },
    ('cat', 'Flea allergy'): {
        'overview': 'Flea allergy is one possible cause of itchy or irritated skin. A photo cannot confirm fleas or an allergy, and other conditions can look similar.',
        'precautions': ['Ask a veterinarian to assess the cat and recommend safe parasite control if appropriate.', 'Do not use dog flea products on a cat; some can be toxic to cats.'],
        'urgent_signs': ['Open sores, severe discomfort, weakness, or the cat eating or drinking much less than usual.'],
        'people_note': '',
        'sources': [{'label': 'Merck Veterinary Manual: Flea allergy dermatitis in dogs and cats', 'url': 'https://www.merckvetmanual.com/integumentary-system/fleas-and-flea-allergy-dermatitis/flea-allergy-dermatitis-in-dogs-and-cats'}],
    },
    ('cat', 'Ringworm'): SCAN_GUIDES[('dog', 'Ringworm')],
    ('cat', 'Scabies'): SCAN_GUIDES[('dog', 'Mange')],
})


def get_scan_guide(species_id, label):
    """Return a safe, plain-language guide for the selected model category."""
    guide = SCAN_GUIDES.get((species_id, label))
    if guide:
        return guide
    return {
        'overview': 'The model matched this photo to one of its image categories. This is a screening hint, not a confirmed diagnosis.',
        'precautions': ['Arrange veterinary advice if the animal has symptoms or the skin change persists.', 'Do not start medication or apply products based only on this image result.'],
        'urgent_signs': _FLOCK_EMERGENCY if species_id == 'bird' else _DOG_EMERGENCY,
        'people_note': '',
        'sources': [],
    }
