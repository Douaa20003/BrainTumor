# Méthodologie

Les quatre modalités T1, T1ce, T2 et FLAIR sont alignées avant normalisation. Les sorties
du modèle sont multilabel : WT (voxel non nul), TC (labels 1 ou 4) et ET (label 4).
Ces régions sont évaluées séparément et ne sont pas traitées comme des classes exclusives.

Les scores vides utilisent une convention Dice/IoU égale à 1 lorsque prédiction et vérité
sont toutes deux vides. Cette convention doit être signalée dans tout rapport.

Le jeu de test est conservé séparément et n'intervient pas dans la sélection des modèles.
