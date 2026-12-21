# Guide Google Colab

1. Ouvrir `00_environment_setup.ipynb`.
2. Vérifier GPU, RAM, disque et Drive.
3. Configurer l'accès officiel à l'édition BraTS choisie.
4. Exécuter un seul patient de test dans les notebooks d'accès/prétraitement.
5. Valider le manifeste et les contrôles qualité.
6. Préparer les données dans Drive.
7. Choisir la configuration et lancer explicitement l'entraînement.
8. Sauvegarder régulièrement les checkpoints.
9. Évaluer une seule fois sur le test isolé.
10. Exporter les résultats et les meilleurs poids.

Les cellules d'entraînement sont des points d'entrée contrôlés et ne s'exécutent pas
automatiquement à l'ouverture.
