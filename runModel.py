"""
IMDB Model Evaluation Script
This script loads the saved IMDB sentiment classification model and evaluates it on the test dataset.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_datasets as tfds
import numpy as np
import os

def prepare_test_dataset(dataset, batch_size=32):
    """Prepare test dataset for evaluation"""
    dataset = dataset.map(lambda x: (x['text'], x['label']))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

def main():
    """Main evaluation function"""
    print("Loading saved model...")
    
    print("Loading saved model...")
    
    print("Loading saved model...")
    
    model = None
    
    # Strategy 1: Try loading various .keras files first (most reliable)
    keras_files = ['model.keras', 'imdb_model.keras']
    for filename in keras_files:
        if os.path.exists(filename):
            try:
                print(f"Attempting to load {filename}...")
                model = keras.models.load_model(filename, safe_mode=False)
                print(f"✓ Successfully loaded model from '{filename}'")
                break
            except Exception as e:
                print(f"✗ Error loading {filename}: {e}")
    
    # Strategy 2: Try loading simplified model with separate vectorizer
    if model is None and os.path.exists('simplified_model.keras') and os.path.exists('text_vectorizer_vocab.pkl'):
        try:
            print("Attempting to load simplified model with separate vectorizer...")
            import pickle
            
            # Load the simplified model
            simplified_model = keras.models.load_model('simplified_model.keras')
            
            # Load the vectorizer vocabulary
            with open('text_vectorizer_vocab.pkl', 'rb') as f:
                vectorizer_config = pickle.load(f)
            
            # Recreate the text vectorization layer
            vectorize_layer = layers.TextVectorization(
                max_tokens=vectorizer_config['max_tokens'],
                output_sequence_length=vectorizer_config['sequence_length'],
                output_mode='int'
            )
            
            # Set the vocabulary
            vectorize_layer.set_vocabulary(vectorizer_config['vocabulary'])
            
            # Create the complete model
            text_input = keras.Input(shape=(), dtype=tf.string, name='text')
            preprocessed = tf.strings.lower(text_input)
            vectorized = vectorize_layer(preprocessed)
            predictions = simplified_model(vectorized)
            model = keras.Model(text_input, predictions)
            
            # Compile the model for evaluation
            model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            print("✓ Successfully reconstructed model from simplified components")
        except Exception as e:
            print(f"✗ Error loading simplified model: {e}")
    
    # Strategy 3: Try loading from SavedModel directories (if complete)
    if model is None:
        savedmodel_dirs = ['savedmodel', 'imdb_savedmodel']
        for dirname in savedmodel_dirs:
            if os.path.exists(dirname) and os.path.exists(os.path.join(dirname, 'saved_model.pb')):
                try:
                    print(f"Attempting to load Keras model from {dirname}...")
                    model = keras.models.load_model(dirname, safe_mode=False)
                    print(f"✓ Successfully loaded Keras model from '{dirname}'")
                    break
                except Exception as e:
                    print(f"✗ Error loading Keras model from {dirname}: {e}")
                    try:
                        # Try loading as raw SavedModel and converting
                        print(f"Attempting to load raw SavedModel from {dirname}...")
                        loaded = tf.saved_model.load(dirname)
                        
                        # Check if it has a serving signature
                        if hasattr(loaded, 'signatures') and 'serving_default' in loaded.signatures:
                            serving_fn = loaded.signatures['serving_default']
                            
                            # Create a wrapper model
                            class SavedModelWrapper(keras.Model):
                                def __init__(self, serving_fn):
                                    super().__init__()
                                    self.serving_fn = serving_fn
                                
                                def call(self, inputs):
                                    return self.serving_fn(inputs)
                                
                                def evaluate(self, dataset, verbose=1):
                                    total_loss = 0
                                    total_correct = 0
                                    total_samples = 0
                                    
                                    for batch_texts, batch_labels in dataset:
                                        predictions = self.serving_fn(batch_texts)
                                        # Get the actual prediction values
                                        pred_values = list(predictions.values())[0]
                                        
                                        # Calculate binary crossentropy loss
                                        loss = tf.keras.losses.binary_crossentropy(batch_labels, pred_values)
                                        total_loss += tf.reduce_mean(loss)
                                        
                                        # Calculate accuracy
                                        pred_binary = tf.cast(pred_values > 0.5, tf.float32)
                                        correct = tf.reduce_sum(tf.cast(tf.equal(pred_binary, tf.cast(batch_labels, tf.float32)), tf.float32))
                                        total_correct += correct
                                        total_samples += len(batch_labels)
                                    
                                    avg_loss = total_loss / len(dataset)
                                    accuracy = total_correct / total_samples
                                    
                                    if verbose:
                                        print(f"Loss: {avg_loss:.4f} - Accuracy: {accuracy:.4f}")
                                    
                                    return avg_loss, accuracy
                            
                            model = SavedModelWrapper(serving_fn)
                            print(f"✓ Successfully loaded and wrapped SavedModel from '{dirname}'")
                            break
                        else:
                            print(f"✗ SavedModel from {dirname} doesn't have serving signature")
                    except Exception as e2:
                        print(f"✗ Error loading raw SavedModel from {dirname}: {e2}")
    
    # Strategy 4: Try extracting from zip file
    if model is None and os.path.exists('savedModel.zip'):
        try:
            print("Attempting to extract and load from zip file...")
            import zipfile
            
            # Create a temporary extraction directory
            extract_dir = 'temp_extracted'
            if os.path.exists(extract_dir):
                import shutil
                shutil.rmtree(extract_dir)
            
            with zipfile.ZipFile('savedModel.zip', 'r') as zipf:
                zipf.extractall(extract_dir)
            
            # Try loading extracted files
            for filename in keras_files:
                extracted_path = os.path.join(extract_dir, filename)
                if os.path.exists(extracted_path):
                    try:
                        model = keras.models.load_model(extracted_path, safe_mode=False)
                        print(f"✓ Successfully loaded model from extracted '{filename}'")
                        break
                    except Exception as e:
                        print(f"✗ Error loading extracted {filename}: {e}")
            
            # Try loading from extracted SavedModel directory
            if model is None:
                for dirname in savedmodel_dirs:
                    extracted_path = os.path.join(extract_dir, dirname)
                    if os.path.exists(extracted_path) and os.path.exists(os.path.join(extracted_path, 'saved_model.pb')):
                        try:
                            model = keras.models.load_model(extracted_path, safe_mode=False)
                            print(f"✓ Successfully loaded model from extracted '{dirname}'")
                            break
                        except Exception as e:
                            print(f"✗ Error loading extracted {dirname}: {e}")
            
            # Try separate files if .keras didn't work
            if model is None:
                simplified_path = os.path.join(extract_dir, 'simplified_model.keras')
                vocab_path = os.path.join(extract_dir, 'text_vectorizer_vocab.pkl')
                
                if os.path.exists(simplified_path) and os.path.exists(vocab_path):
                    try:
                        import pickle
                        
                        # Load the simplified model
                        simplified_model = keras.models.load_model(simplified_path)
                        
                        # Load the vectorizer vocabulary
                        with open(vocab_path, 'rb') as f:
                            vectorizer_config = pickle.load(f)
                        
                        # Recreate the text vectorization layer
                        vectorize_layer = layers.TextVectorization(
                            max_tokens=vectorizer_config['max_tokens'],
                            output_sequence_length=vectorizer_config['sequence_length'],
                            output_mode='int'
                        )
                        
                        # Set the vocabulary
                        vectorize_layer.set_vocabulary(vectorizer_config['vocabulary'])
                        
                        # Create the complete model
                        text_input = keras.Input(shape=(), dtype=tf.string, name='text')
                        preprocessed = tf.strings.lower(text_input)
                        vectorized = vectorize_layer(preprocessed)
                        predictions = simplified_model(vectorized)
                        model = keras.Model(text_input, predictions)
                        
                        # Compile the model for evaluation
                        model.compile(
                            optimizer='adam',
                            loss='binary_crossentropy',
                            metrics=['accuracy']
                        )
                        
                        print("✓ Successfully reconstructed model from extracted components")
                    except Exception as e:
                        print(f"✗ Error loading from extracted separate files: {e}")
                        
        except Exception as e:
            print(f"✗ Error extracting from zip: {e}")
    
    if model is None:
        print("✗ Failed to load model from any available source")
        print("Available files:")
        for item in os.listdir('.'):
            if any(ext in item.lower() for ext in ['.keras', '.h5', '.zip', 'model']):
                print(f"  - {item}")
        return
    
    print("Loading IMDB test dataset...")
    
    # Load the test split of IMDB dataset
    test_ds = tfds.load(
        'imdb_reviews',
        split='test',
        as_supervised=False
    )
    
    print(f"Test dataset size: {len(list(test_ds))}")
    
    # Prepare test dataset
    test_dataset = prepare_test_dataset(test_ds, batch_size=32)
    
    print("Evaluating model on test dataset...")
    
    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)
    
    print("\n" + "="*50)
    print("FINAL TEST RESULTS:")
    print("="*50)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Accuracy (%): {test_accuracy * 100:.2f}%")
    print("="*50)
    
    # Additional evaluation metrics
    print("\nGenerating predictions for detailed analysis...")
    
    # Get predictions for a subset to calculate additional metrics
    predictions = []
    true_labels = []
    
    for batch in test_dataset.take(10):  # Take first 10 batches for detailed analysis
        texts, labels = batch
        try:
            preds = model.predict(texts, verbose=0)
            
            # Handle different prediction formats
            if isinstance(preds, dict):
                # If predictions are in dictionary format (from SavedModel)
                pred_values = list(preds.values())[0]
            else:
                # If predictions are direct numpy array
                pred_values = preds
            
            # Ensure predictions are properly formatted
            if hasattr(pred_values, 'numpy'):
                pred_values = pred_values.numpy()
            
            # Convert to flat numpy array of floats
            if isinstance(pred_values, (list, np.ndarray)):
                pred_values = np.array(pred_values).flatten().astype(float)
            
            predictions.extend(pred_values)
            true_labels.extend(labels.numpy())
        except Exception as e:
            print(f"Error getting predictions for batch: {e}")
            # Skip this batch and continue
            continue
    
    if len(predictions) > 0 and len(true_labels) > 0:
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        # Convert probabilities to binary predictions
        binary_preds = (predictions > 0.5).astype(int)
        
        # Calculate additional metrics
        from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
        
        try:
            precision = precision_score(true_labels, binary_preds)
            recall = recall_score(true_labels, binary_preds)
            f1 = f1_score(true_labels, binary_preds)
            
            print(f"\nDetailed Metrics (on subset):")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            
            # Show confusion matrix
            cm = confusion_matrix(true_labels, binary_preds)
            print(f"\nConfusion Matrix:")
            print(f"True Negative: {cm[0,0]}, False Positive: {cm[0,1]}")
            print(f"False Negative: {cm[1,0]}, True Positive: {cm[1,1]}")
        except Exception as e:
            print(f"Error calculating detailed metrics: {e}")
    else:
        print("Could not generate predictions for detailed analysis")
    
    # Test with a few sample predictions
    print("\nSample Predictions:")
    sample_texts = [
        "This movie was absolutely fantastic! Great acting and plot.",
        "Terrible movie, waste of time. Very boring and poorly made.",
        "The movie was okay, nothing special but not bad either."
    ]
    
    for i, text in enumerate(sample_texts):
        try:
            pred = model.predict([text], verbose=0)
            
            # Handle different prediction formats
            if isinstance(pred, dict):
                # If predictions are in dictionary format (from SavedModel)
                pred_value = list(pred.values())[0][0]
            else:
                # If predictions are direct numpy array
                pred_value = pred[0][0]
            
            # Ensure prediction is a scalar value
            if hasattr(pred_value, 'numpy'):
                pred_value = pred_value.numpy()
            
            # Convert to float to ensure it's a scalar
            if isinstance(pred_value, (np.ndarray, list)):
                pred_value = float(pred_value.flatten()[0] if hasattr(pred_value, 'flatten') else pred_value[0])
            else:
                pred_value = float(pred_value)
            
            sentiment = "Positive" if pred_value > 0.5 else "Negative"
            print(f"Text {i+1}: {text}")
            print(f"Prediction: {pred_value:.4f} ({sentiment})\n")
        except Exception as e:
            print(f"Error predicting text {i+1}: {e}")
            print(f"Debug info - prediction type: {type(pred) if 'pred' in locals() else 'N/A'}")
            if 'pred' in locals():
                print(f"Debug info - prediction value: {pred}\n")
            else:
                print()

if __name__ == "__main__":
    main()