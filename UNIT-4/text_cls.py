from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "I love this movie","This film is great",
    "I hate this movie","This film is bad"
]

labels = [1, 1, 0, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

test_text = ["This movie is not acceptable"]
test_vector = vectorizer.transform(test_text)

print(model.predict(test_vector))
