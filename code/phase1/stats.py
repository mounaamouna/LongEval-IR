
import re, math, random
from collections import Counter
import numpy as np
from scipy import stats as sp_stats

TAG = re.compile(r"<[^>]+>")


def read_trec(paths, max_docs=None):
    if isinstance(paths, str):
        paths = [paths]
    n = 0
    for p in paths:
        docno, buf, in_doc = None, [], False
        with open(p, encoding="utf-8", errors="ignore") as f:
           for line in f:
                if "<DOC>" in line:
                    docno, buf, in_doc = None, [], True
                    continue
                if not in_doc:
                    continue
                if "<DOCNO>" in line:
                    docno = TAG.sub("", line).strip()
                elif "<DOCID>" in line:
                    continue
                elif "</DOC>" in line:
                    yield docno, " ".join(buf)
                    n += 1
                    in_doc = False
                    if max_docs and n >= max_docs:
                        return
                else:
                    buf.append(TAG.sub(" ", line))


def collect(docs, preprocess, mattr_sample=200_000):

    tf, df = Counter(), Counter()
    lengths, docnos, vocab_growth = [], [], []
    mattr_tokens, T = [], 0
    next_check = 10
    for i, (docno, text) in enumerate(docs):
        if i % 50_000 == 0:
           print(f"{i} documents traités...", flush=True)
        toks = preprocess(text)
        lengths.append(len(toks))
        docnos.append(docno)
        tf.update(toks)
        df.update(set(toks))
        T += len(toks)
        if len(mattr_tokens) < mattr_sample:
            mattr_tokens.extend(toks)
        while T >= next_check:              
            vocab_growth.append((next_check, len(tf)))
            next_check = int(next_check * 1.3) + 1
    vocab_growth.append((T, len(tf)))
    return dict(tf=tf, df=df, lengths=np.array(lengths), docnos=docnos,
                vocab_growth=vocab_growth, mattr_tokens=mattr_tokens, T=T)


def mattr(tokens, window=100):
    
    if len(tokens) < window:
        return len(set(tokens)) / max(len(tokens), 1)
    c = Counter(tokens[:window]); s = [len(c)]
    for i in range(window, len(tokens)):
        out, inn = tokens[i - window], tokens[i]
        c[out] -= 1
        if c[out] == 0: del c[out]
        c[inn] += 1
        s.append(len(c))
    return float(np.mean(s)) / window


def zipf_exponent(tf):
    freqs = np.array(sorted(tf.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1)
    res = sp_stats.linregress(np.log(ranks), np.log(freqs))
    return -res.slope, res.rvalue ** 2


def summary(d):
    tf, df, L = d["tf"], d["df"], d["lengths"]
    N, T, V = len(L), d["T"], len(tf)
    hapax = sum(1 for c in tf.values() if c == 1)
    alpha, r2 = zipf_exponent(tf)
    idf = {
    t: math.log10(N / n)
    for t, n in df.items()
    if n > 0 and N > 0
}
    return {
        "N documents": N, "T tokens": T, "Longueur moyenne": round(T / N, 1),
        "Longueur min": int(L.min()), "Longueur max": int(L.max()),
        "Longueur médiane": float(np.median(L)), "Écart-type longueur": round(float(L.std()), 1),
        "V (vocabulaire)": V, "TTR (V/T)": round(V / T, 5),
        "MATTR(100)": round(mattr(d["mattr_tokens"]), 4),
        "Hapax": hapax, "% hapax dans V": round(100 * hapax / V, 1),
        "Exposant de Zipf α": round(alpha, 3), "R² (Zipf)": round(r2, 3),
        "Top 20 mots": tf.most_common(20),
        "Top termes IDF": sorted(idf, key=idf.get, reverse=True)[:20],
    }
