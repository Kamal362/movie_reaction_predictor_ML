"""
Simple test script to verify TensorFlow and TFDS installation
"""

def test_imports():
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow {tf.__version__} imported successfully")
        
        import tensorflow_datasets as tfds
        print(f"✓ TensorFlow Datasets imported successfully")
        
        import numpy as np
        print(f"✓ NumPy {np.__version__} imported successfully")
        
        # Test basic TensorFlow functionality
        x = tf.constant([1, 2, 3])
        print(f"✓ Basic TensorFlow operations work: {x}")
        
        # Test IMDB dataset availability (just metadata, no download)
        info = tfds.builder_info('imdb_reviews')
        print(f"✓ IMDB dataset available: {info.splits}")
        
        print("\n🎉 All dependencies are working correctly!")
        print("You can now run the training script: python buildAndTrainIMDBModel.py")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install missing dependencies with: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_imports()