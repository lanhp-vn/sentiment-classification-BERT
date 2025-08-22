# Sentiment Classification with BERT - Multi-Layer Feature Extraction

This project implements a sentiment classification model using BERT (Bidirectional Encoder Representations from Transformers) with multi-layer feature extraction on the IMDB movie reviews dataset.

## Project Overview

The project explores how to leverage multiple layers of a BERT model to improve sentiment classification performance. Instead of using only the final layer output, this implementation extracts features from intermediate encoder layers and combines them for better classification accuracy.

## Dataset

- **Dataset**: IMDB Reviews Dataset
- **Task**: Binary sentiment classification (positive/negative)
- **Training samples**: 20,000
- **Validation samples**: 5,000  
- **Test samples**: 25,000
- **Reference**: [Stanford AI Lab IMDB Dataset](http://ai.stanford.edu/~amaas/data/sentiment/)

## Model Architecture

### BERT Model Configuration
- **Model**: `small_bert/bert_en_uncased_L-4_H-128_A-2`
- **Layers**: 4 Transformer-encoder blocks
- **Hidden states**: 128
- **Attention heads**: 2
- **Source**: [TensorFlow Hub](https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-128_A-2/1)

### Multi-Layer Feature Extraction
The model extracts features from layers 1 and 2 of the BERT encoder and concatenates them:
```python
layer1, layer2 = outputs["encoder_outputs"][1], outputs["encoder_outputs"][2]
concatenated_embeddings = tf.concat((layer1, layer2), axis=-1)
```

### Classification Head
- Flatten layer
- Dense layer (128 units, ReLU activation)
- Dropout (0.2)
- Dense layer (64 units, ReLU activation) 
- Dropout (0.2)
- Output layer (1 unit, sigmoid activation)

## Results

### Training Performance
- **Training Accuracy**: 95.93%
- **Validation Accuracy**: 81.90%
- **Test Accuracy**: 80.75%
- **Test Loss**: 0.4477

### Training Details
- **Optimizer**: Adam (learning rate: 2e-5)
- **Loss Function**: Binary Crossentropy
- **Batch Size**: 16
- **Epochs**: 10 (with early stopping)
- **Early Stopping**: Patience of 5 epochs

### Sample Predictions
The model successfully classifies sample reviews:
- "It is a cool movie. The graphics and the animation are awesome." → **Positive** (99.99%)
- "The movie was really bad. I would not recommend it to anyone." → **Negative** (0.79%)
- "The cinematography of the movie is quite impressive. The plot is quite predictable." → **Positive** (94.81%)

## Key Features

1. **Multi-Layer Feature Extraction**: Leverages intermediate BERT layers for richer feature representation
2. **Fine-tuning**: BERT encoder is trainable for domain adaptation
3. **Regularization**: Dropout layers prevent overfitting
4. **Early Stopping**: Prevents overfitting by monitoring validation loss
5. **Preprocessing**: Uses TensorFlow Hub preprocessing module for BERT inputs

## Dependencies

- TensorFlow 2.x
- TensorFlow Hub
- TensorFlow Text
- TensorFlow Datasets
- NumPy
- Matplotlib

## Usage

The project is implemented as a Jupyter notebook (`MAIN.ipynb`) that can be run on Google Colab. The notebook includes:

1. Data loading and preprocessing
2. Model architecture definition
3. Training with early stopping
4. Evaluation on test set
5. Visualization of training progress
6. Sample predictions

## Technical Insights

- The model shows signs of overfitting (high training accuracy vs lower validation/test accuracy)
- Multi-layer feature extraction provides richer representations than single-layer approaches
- The small BERT model (4 layers) offers a good balance between performance and computational efficiency
- Early stopping helps prevent severe overfitting while maintaining reasonable performance

## Future Improvements

- Experiment with different layer combinations
- Implement attention mechanisms for layer weighting
- Add more regularization techniques
- Try different BERT model sizes
- Implement cross-validation for more robust evaluation
