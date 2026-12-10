# Resume Classification System

## Project Overview

The Resume Classification System is a Deep Learning and Natural Language Processing (NLP) project designed to automatically classify resumes into different job categories based on their textual content.

The project uses text preprocessing, tokenization, sequence padding, word embeddings, and a Bidirectional LSTM neural network to understand resume content and predict its corresponding category.

## Objectives

- Automate resume classification.
- Process and clean raw resume text.
- Convert textual data into numerical sequences.
- Train a deep learning model for multi-class classification.
- Improve classification through validation and early stopping.

## Technologies Used

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (NLP)

## Project Workflow

1. **Dataset Collection:** Downloaded the Resume Dataset from Kaggle.
2. **Data Preprocessing:** Selected resume text and category columns, handled text cleaning, removed HTML tags, special characters, and unnecessary spaces.
3. **Label Encoding:** Converted job categories into numerical labels using LabelEncoder.
4. **Tokenization:** Converted resume text into numerical sequences using Keras Tokenizer.
5. **Sequence Padding:** Applied padding to make all sequences a fixed length of 1000.
6. **Data Splitting:** Divided the dataset into 80% training and 20% testing data using stratified splitting.
7. **Model Building:** Developed a Bidirectional LSTM model with an Embedding layer, Dropout layers, and Dense layers.
8. **Model Training:** Used Adam optimizer, categorical prediction through Softmax, and Early Stopping to monitor validation loss.

## Deep Learning Architecture

- Input Layer
- Embedding Layer (128 dimensions)
- Bidirectional LSTM (128 units)
- Dropout (0.4)
- Dense Layer (64 units, ReLU)
- Dropout (0.3)
- Output Layer (Softmax)

## Dataset

Source: [Resume Dataset - Kaggle](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)

The dataset contains resume text and corresponding job categories.

## Model Configuration

- Vocabulary Size: 15,000
- Maximum Sequence Length: 1,000
- Embedding Dimension: 128
- Optimizer: Adam
- Learning Rate: 0.0005
- Batch Size: 32
- Maximum Epochs: 20
- Early Stopping Patience: 3

## How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Open the notebook using Google Colab or Jupyter Notebook.
4. Run the cells sequentially.
5. Download the dataset when prompted by the notebook.

## Installation

```bash
pip install numpy pandas tensorflow scikit-learn opendatasets
```

## Future Improvements

- Add resume upload functionality.
- Develop a web-based resume classification interface.
- Evaluate model performance using a classification report and confusion matrix.
- Improve classification performance with additional training data.

## Author

Developed as a Data Science and Deep Learning project.
