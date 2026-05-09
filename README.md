# Spam Email Detection using Machine Learning

This project predicts whether an email/message is Spam or Ham (Not Spam) using Machine Learning and Natural Language Processing (NLP) techniques.

## Project Overview

Spam emails are unwanted messages sent in bulk, often containing:
- Advertisements
- Fraudulent offers
- Phishing links
- Malicious content

This Machine Learning model classifies messages into:
- Spam
- Ham (Not Spam)

using text processing and classification algorithms.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK

## Machine Learning Algorithm

- Multinomial Naive Bayes

## NLP Technique Used

- TF-IDF Vectorization

## Features

- Data preprocessing
- Text cleaning
- TF-IDF feature extraction
- Machine learning model training
- Spam prediction system
- Accuracy evaluation
- Classification report generation
- Confusion matrix analysis

## Dataset Features

- Message Category (Spam/Ham)
- Message Text

## How to Run

Install required libraries:

```bash
pip install pandas numpy scikit-learn nltk
```

Run the project:

```bash
python spam_detector.py
```

## Project Structure

```text
Spam-Email-Detection
│
├── .gitignore
├── README.md
├── requirements.txt
├── spam.csv
└── spam_detector.py
```

## Output

- Training Accuracy
- Testing Accuracy
- Classification Report
- Confusion Matrix
- Spam/Ham Prediction

## Future Improvements

- GUI integration using Tkinter
- Flask web deployment
- Real-time email filtering
- Deep Learning NLP models
- Email API integration

## Author

Sangni