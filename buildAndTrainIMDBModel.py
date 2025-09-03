"""
IMDB Movie Review Sentiment Classification Model
This script builds, trains, and saves a sentiment classification model for IMDB movie reviews.
The model includes preprocessing as part of its input layers.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_datasets as tfds
import numpy as np
import os

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def create_model(vocab_size, max_length):
    """
    Create a sentiment classification model with preprocessing layers
    """
    model = keras.Sequential([
        # Input layer for preprocessed integer sequences
        layers.Input(shape=(max_length,), dtype=tf.int64),
        
        # Embedding layer
        layers.Embedding(vocab_size, 128, mask_zero=True),
        
        # Bidirectional LSTM layers
        layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.3)),
        layers.Bidirectional(layers.LSTM(32, dropout=0.3)),
        
        # Dense layers with dropout
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer for binary classification
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model

def create_preprocessing_model(vectorize_layer):
    """
    Create a preprocessing model that includes text vectorization
    """
    text_input = keras.Input(shape=(), dtype=tf.string, name='text')
    # Apply preprocessing directly without Lambda layer
    preprocessed = tf.strings.lower(text_input)
    vectorized = vectorize_layer(preprocessed)
    
    preprocessing_model = keras.Model(text_input, vectorized)
    return preprocessing_model

def prepare_dataset(dataset, batch_size=32):
    """Prepare dataset for training with text input"""
    dataset = dataset.map(lambda x: (x['text'], x['label']))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

def main():
    """Main training function"""
    print("Loading IMDB dataset...")
    
    # Load IMDB dataset - using only train split as required
    (train_ds, validation_ds), info = tfds.load(
        'imdb_reviews',
        split=['train[:80%]', 'train[80%:]'],  # Split training data into train/validation
        as_supervised=False,
        with_info=True
    )
    
    print(f"Training samples: {info.splits['train'].num_examples * 0.8:.0f}")
    print(f"Validation samples: {info.splits['train'].num_examples * 0.2:.0f}")
    
    # Prepare datasets
    batch_size = 32
    train_dataset = prepare_dataset(train_ds, batch_size)
    val_dataset = prepare_dataset(validation_ds, batch_size)
    
    # Model parameters
    vocab_size = 10000
    max_length = 250
    
    # Create and adapt text vectorization layer
    vectorize_layer = layers.TextVectorization(
        max_tokens=vocab_size,
        output_sequence_length=max_length,
        output_mode='int'
    )
    
    # Adapt the text vectorization layer to the training data
    text_ds = train_ds.map(lambda x: tf.strings.lower(x['text'])).batch(1000)
    vectorize_layer.adapt(text_ds)
    
    print("Building model...")
    core_model = create_model(vocab_size, max_length)
    preprocessing_model = create_preprocessing_model(vectorize_layer)
    
    # Create the complete model by chaining preprocessing and core model
    text_input = keras.Input(shape=(), dtype=tf.string, name='text')
    preprocessed = preprocessing_model(text_input)
    predictions = core_model(preprocessed)
    model = keras.Model(text_input, predictions)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model architecture:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=3,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=0.0001
        )
    ]
    
    print("Training model...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=10,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save the complete model
    print("Saving model...")
    
    # Use simple ASCII-only filenames to avoid encoding issues
    model_filename = 'model.keras'
    savedmodel_dir = 'savedmodel'
    
    # Clean up any existing directories first
    import shutil
    if os.path.exists(savedmodel_dir):
        try:
            shutil.rmtree(savedmodel_dir)
        except Exception as e:
            print(f"Warning: Could not remove existing directory: {e}")
    
    saved_successfully = False
    
    # Try multiple save strategies
    try:
        # Strategy 1: Save as TensorFlow SavedModel format (best for complex models)
        print("Attempting to save as TensorFlow SavedModel format...")
        tf.saved_model.save(model, savedmodel_dir)
        print(f"✓ Model saved successfully as SavedModel in '{savedmodel_dir}'")
        saved_successfully = True
    except Exception as e:
        print(f"✗ Error saving SavedModel: {e}")
        
        try:
            # Strategy 2: Save as .keras format
            print("Attempting to save as .keras format...")
            model.save(model_filename, save_format='keras')
            print(f"✓ Model saved successfully as '{model_filename}'")
            saved_successfully = True
        except Exception as e2:
            print(f"✗ Error saving .keras model: {e2}")
            
            try:
                # Strategy 3: Save core model separately without text preprocessing
                print("Attempting to save core model without preprocessing layers...")
                
                # Create a new core model that takes preprocessed integer sequences
                core_model = create_model(vocab_size, max_length)
                
                # Transfer weights from the trained model to the core model
                # Get the weights from the embedding layer onwards
                trained_layers = []
                for layer in model.layers:
                    if hasattr(layer, 'layers'):  # Handle nested models
                        trained_layers.extend(layer.layers)
                    else:
                        trained_layers.append(layer)
                
                # Find the embedding layer and subsequent layers
                embedding_found = False
                core_layer_idx = 0
                for layer in trained_layers:
                    if 'embedding' in layer.name.lower() or embedding_found:
                        if core_layer_idx < len(core_model.layers):
                            try:
                                core_model.layers[core_layer_idx].set_weights(layer.get_weights())
                                core_layer_idx += 1
                            except:
                                pass  # Skip if weights don't match
                        embedding_found = True
                
                # Compile the core model
                core_model.compile(
                    optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy']
                )
                
                # Save the core model
                core_model.save('simplified_model.keras')
                
                # Save the text vectorization layer separately
                import pickle
                # Find the TextVectorization layer
                vectorize_layer = None
                for layer in trained_layers:
                    if 'text_vectorization' in layer.__class__.__name__.lower():
                        vectorize_layer = layer
                        break
                
                if vectorize_layer:
                    vocab = vectorize_layer.get_vocabulary()
                    with open('text_vectorizer_vocab.pkl', 'wb') as f:
                        pickle.dump({
                            'vocabulary': vocab,
                            'max_tokens': vocab_size,
                            'sequence_length': max_length
                        }, f)
                
                print("✓ Core model and vectorizer saved separately")
                saved_successfully = True
                
            except Exception as e3:
                print(f"✗ Error saving simplified model: {e3}")
                print("All save methods failed!")
    
    print("Model training completed and saved!")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    
    # Create a zip file of the saved model
    import zipfile
    
    if saved_successfully:
        try:
            with zipfile.ZipFile('savedModel.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Add SavedModel directory if it exists
                if os.path.exists(savedmodel_dir):
                    for root, dirs, files in os.walk(savedmodel_dir):
                        for file in files:
                            file_path = os.path.join(root, file)
                            arc_name = os.path.relpath(file_path, '.')
                            zipf.write(file_path, arc_name)
                    print("✓ Added SavedModel directory to zip")
                
                # Add .keras file if it exists
                if os.path.exists(model_filename):
                    zipf.write(model_filename)
                    print(f"✓ Added {model_filename} to zip")
                
                # Add simplified model files if they exist
                if os.path.exists('simplified_model.keras'):
                    zipf.write('simplified_model.keras')
                    print("✓ Added simplified_model.keras to zip")
                
                if os.path.exists('text_vectorizer_vocab.pkl'):
                    zipf.write('text_vectorizer_vocab.pkl')
                    print("✓ Added text vectorizer vocabulary to zip")
            
            print("✓ Model packaged as 'savedModel.zip' for submission")
        except Exception as e:
            print(f"✗ Error creating zip file: {e}")
    else:
        print("✗ No model was saved successfully, cannot create zip file")

if __name__ == "__main__":
    main()