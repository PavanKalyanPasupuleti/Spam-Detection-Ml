# ==============================
# 1️⃣ Upload File
# ==============================
from google.colab import files
uploaded = files.upload()

# ==============================
# 2️⃣ Import Libraries
# ==============================
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==============================
# 3️⃣ Load Dataset
# ==============================
data = pd.read_csv("spam.csv", encoding='latin-1')

data = data[['v1', 'v2']]
data['v1'] = data['v1'].map({'ham':0, 'spam':1})

# ==============================
# 4️⃣ Text to Numbers
# ==============================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['v2'])
y = data['v1']

# ==============================
# 5️⃣ Train Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ==============================
# 6️⃣ Train Model
# ==============================
model = MultinomialNB()
model.fit(X_train, y_train)

# ==============================
# 7️⃣ Accuracy
# ==============================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ==============================
# 8️⃣ Single Text Prediction
# ==============================
labels = {0: "Not Spam", 1: "Spam"}

user_text = ["You won 10 lakh prize click this link now"]

user_vector = vectorizer.transform(user_text)
prediction = model.predict(user_vector)

print("Prediction:", labels[prediction[0]])