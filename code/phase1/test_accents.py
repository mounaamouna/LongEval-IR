import pyterrier as pt
from preprocessing import _STOPWORDS, preprocess_text

SEULS = set("abcdefghijklmnopqrstuvwxyz0123456789")

phrase = "L'été à Noël : un café jamaïque, une épée, des élèves et un hôtel."

indexer = pt.IterDictIndexer(
    r"D:\projet_ri\index_mini4",
    meta={"docno": 20},
    tokeniser="UTFTokeniser",
    stopwords=sorted(_STOPWORDS | SEULS),
    stemmer="FrenchSnowballStemmer",
)
indexref = indexer.index([{"docno": "d1", "text": phrase}])
index = pt.IndexFactory.of(indexref)

print("TERRIER :", sorted(kv.getKey() for kv in index.getLexicon()))
print("PYTHON  :", sorted(preprocess_text(phrase)))