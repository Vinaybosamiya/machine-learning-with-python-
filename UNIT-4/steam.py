from nltk.stem import PorterStemmer

steam=PorterStemmer()
# w=["Dictionary","information","playing","reading"]
w=["playing", "played", "studies", "caring"]
for w1 in w:
    print(w1,"=>",steam.stem(w1))