Music Genre Classification Project
==================================

Project Organization
--------------------
This archive contains the source code and trained model for the Music Genre 
Classification project. Below is a description of the files and directories included:

1. run.py
   - The main execution script for the demonstration.
   - It automatically loads the trained model and runs inference on the sample 
     audio file located in the 'submission_data' folder.
   - Usage: python run.py

2. train_final_model.py
   - The script used to train the final CNN model.
   - Contains the configuration, training loop, and augmentation logic.
   - Saves the best model to the 'models' directory.

3. utils.py
   - Contains shared utility functions used by the training script.
   - Handles data loading, normalization, and device selection (CPU/GPU).

4. Music Genre Classification Presentation.pptx
   - The project presentation slides.
   - Summarizes the problem statement, experimental methodology, results, and final conclusions.

5. submission_data/
   - Directory containing sample audio for the demo.
   - File: 'disco.00001.wav' (The sample used by run.py).
