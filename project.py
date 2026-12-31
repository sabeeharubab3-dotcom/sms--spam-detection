import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
data = pd.read_csv(url, sep="\t", names=["label", "message"])

print("Total Messages:", len(data))
print(data.head())

data["label"] = data["label"].map({"spam": 1, "ham": 0})

X = data["message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = MultinomialNB()
model.fit(X_train_vec, y_train)

prediction = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, prediction) * 100, "%")

while True:
    msg = input("\nEnter message (q to exit): ")
    if msg.lower() == "q":
        break
    vec = vectorizer.transform([msg])
    result = model.predict(vec)[0]
    print("Result: SPAM" if result == 1 else "Result: NORMAL")