# SmartVet veterinary review checklist

**Review state: Pending.** This file records a request for review; it is not evidence of veterinary approval or clinical validation. SmartVet must not be described as professionally verified until a qualified veterinarian has completed and signed an independent review.

## Scope to review

- Dog image classes: Invalid, Healthy, Mange, Ringworm, Skin Tumor, Ticks.
- Cat image classes: Healthy, Dermatitis, Flea allergy, Ringworm, Scabies. The experimental candidate scored 66.1% on its current 112-image held-out set; inspect its class metrics and errors in `models/cat_skin_five_class_expanded_evaluation.txt`.
- Cattle image classes: Healthy, Foot-and-mouth, Lumpy skin.
- Bird image classes: Healthy, Coccidiosis, Newcastle disease, Salmonellosis.
- The species scan uses separate classifiers selected by the user. The models do not reject unrelated photos reliably for cat, cattle, or bird.
- The tabular Animal Health page returns similar dataset records, not a trained or clinically validated disease probability.
- The four-species combined held-out score is unavailable until dog test data is added. Any partial score must be labeled with the evaluated species and test counts.

## Questions for the reviewer

1. Are the disease labels and image examples clinically coherent for each species?
2. Which visible signs require immediate isolation, urgent veterinary attention, or reporting to animal-health authorities?
3. Are the care text, first-aid language, zoonotic warnings, and triage thresholds safe, jurisdiction-appropriate, and appropriately cautious?
4. What image conditions or look-alike diseases are likely to cause unsafe false reassurance?
5. What additional image sources, animal-level splits, negative classes, calibration, and prospective evaluation are needed before any real-world pilot?
6. Which wording should be changed so users understand the system's uncertainty and seek professional care?

## Review record

- Reviewer name and credentials:
- Veterinary specialty / species reviewed:
- Country or jurisdiction:
- Date and version/commit reviewed:
- Materials and sample cases reviewed:
- Findings and required changes:
- Approval scope, if any (do not imply broader validation):
- Reviewer signature or written confirmation:
