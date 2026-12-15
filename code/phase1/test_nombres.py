import pyterrier as pt
from preprocessing import _STOPWORDS, preprocess_text

phrase = "loi 2022 code 75008 appel 15 numero 123 reference 1801a6 taille 3m prix 12000 euros"

indexer = pt.IterDictIndexer(
    r"D:\projet_ri\index_mini2",
    meta={"docno": 20},
    tokeniser="UTFTokeniser",
    stopwords=sorted(_STOPWORDS),
    stemmer="FrenchSnowballStemmer",
)
indexref = indexer.index([{"docno": "d1", "text": phrase}])
index = pt.IndexFactory.of(indexref)

print("TERRIER :", sorted(kv.getKey() for kv in index.getLexicon()))
print("PYTHON  :", sorted(preprocess_text(phrase)))