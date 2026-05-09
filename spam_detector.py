import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
mail_data = pd.read_csv('spam.csv', encoding='latin-1')

# Keep only required columns
mail_data = mail_data[['v1', 'v2']]

# Rename columns
mail_data.columns = ['Category', 'Message']

# Convert labels into numbers
mail_data['Category'] = mail_data['Category'].map({
    'ham': 0,
    'spam': 1
})

# Separate data and labels
X = mail_data['Message']
Y = mail_data['Category']

# Split data into training and testing
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=3
)

# Convert text into numerical features
feature_extraction = TfidfVectorizer(
    min_df=1,
    stop_words='english',
    lowercase=True
)

X_train_features = feature_extraction.fit_transform(X_train)
X_test_features = feature_extraction.transform(X_test)

# Train model
model = MultinomialNB()

model.fit(X_train_features, Y_train)

print("Model Trained Successfully")

# Predictions
prediction_train = model.predict(X_train_features)
prediction_test = model.predict(X_test_features)

# Accuracy
training_accuracy = accuracy_score(Y_train, prediction_train)
testing_accuracy = accuracy_score(Y_test, prediction_test)

print("Training Accuracy:", training_accuracy)
print("Testing Accuracy:", testing_accuracy)

# Detailed evaluation
print("\nClassification Report:\n")
print(classification_report(Y_test, prediction_test))

print("\nConfusion Matrix:\n")
print(confusion_matrix(Y_test, prediction_test))

# -----------------------------------
# Spam Detection System
# -----------------------------------

input_mail = [
    "Congratulations! You have won a free lottery ticket"
]

# Convert input text to feature vector
input_data_features = feature_extraction.transform(input_mail)

# Predict
prediction = model.predict(input_data_features)

print("\nPrediction:", prediction)

if prediction[0] == 1:
    print("Spam Mail")
else:
    print("Ham Mail")