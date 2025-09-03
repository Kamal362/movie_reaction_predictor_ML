# IMDB Sentiment Classification - Assignment 5

This project implements a binary sentiment classification model for IMDB movie reviews using TensorFlow.

## Files Description

1. **buildAndTrainIMDBModel.py** - Main training script that:
   - Loads IMDB dataset from TensorFlow Datasets
   - Creates a Bidirectional LSTM model with preprocessing layers
   - Trains the model and saves it as 'imdb_sentiment_model.keras'
   - Creates 'savedModel.zip' containing the trained model

2. **runModel.py** - Evaluation script that:
   - Loads the saved model
   - Evaluates performance on IMDB test dataset  
   - Prints loss and accuracy metrics
   - Shows sample predictions

3. **requirements.txt** - Required Python packages

## Model Architecture

- Text preprocessing (lowercase conversion)
- Text vectorization (max 10,000 tokens, sequence length 250)
- Embedding layer (128 dimensions)
- Bidirectional LSTM layers (64 and 32 units)
- Dense layers with dropout for regularization
- Sigmoid output for binary classification

## Usage Instructions

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Train the model:
   ```
   python buildAndTrainIMDBModel.py
   ```
   This will create:
   - `imdb_sentiment_model.keras` - The trained model
   - `savedModel.zip` - Zipped model file for submission

3. Evaluate the model:
   ```
   python runModel.py
   ```

## Key Features

- Uses only training split for training/validation (80/20 split of train data)
- Test split reserved exclusively for final evaluation
- Preprocessing integrated into model architecture
- Early stopping and learning rate reduction callbacks
- Comprehensive evaluation with multiple metrics

## Expected Performance

The model should achieve >85% accuracy on the IMDB test set with proper training.