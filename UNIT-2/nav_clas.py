from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["Win money now", "Project meeting tomorrow","win mobile Jay hind",
         "meet tomorrow at college"]
labels = [1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)
data=vectorizer.transform(["Jay Hind vande matram"])
pred=model.predict(data)
print(pred)