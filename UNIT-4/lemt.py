# FIRST EXECUTE THIS BOTH LINE IN TERMINAL
# import nltk
# nltk.download('wordnet')


from nltk.stem import WordNetLemmatizer

lmt=WordNetLemmatizer()
# w=["Dictionary","information","playing","reading"]
w=["playing", "played", "studies", "caring"]
for w1 in w:
    print(w1,"=>",lmt.lemmatize(w1))