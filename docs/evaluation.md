# Évaluation

Les métriques sont calculées séparément pour WT, TC et ET. Les masques sont multilabel et
peuvent se chevaucher. La convention adoptée pour deux masques vides est un score de 1.

Dice, IoU, précision, rappel, sensibilité et spécificité sont disponibles dans
`brain_tumor_ai.evaluation.metrics`. HD95 sera ajouté lorsque la dépendance de distance et
la convention de gestion des masques vides auront été validées sur les données réelles.
