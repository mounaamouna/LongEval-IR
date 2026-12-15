import glob
from collections import Counter, defaultdict
from stats import read_trec
from preprocessing import preprocess_text, _stem

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

FR = {"le", "la", "les", "des", "et", "est", "pour", "dans", "que", "une"}
EN = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "this"}

vocab = {"fr": Counter(), "en": Counter()}

for f in sorted(glob.glob(CORPUS_GLOB)):
    for docno, texte in read_trec(f, max_docs=30):
        mots = texte.lower().split()
        nb_fr = sum(m in FR for m in mots)
        nb_en = sum(m in EN for m in mots)
        if nb_fr == nb_en:
            continue
        langue = "fr" if nb_fr > nb_en else "en"
        vocab[langue].update(preprocess_text(texte, stem=False))

for langue, cpt in vocab.items():
    racines = defaultdict(list)
    for mot, n in cpt.items():
        racines[_stem(mot)].append((mot, n))
    print(f"\n=== Documents estimés {langue.upper()} ===")
    print("Mots différents avant stemming :", len(cpt))
    print("Racines différentes après      :", len(racines))
    print("Réduction du vocabulaire       : {:.1f} %".format(100 * (1 - len(racines) / len(cpt))))
    gros = sorted(racines.values(), key=lambda v: -sum(n for _, n in v))[:12]
    print("Exemples de regroupements (les plus fréquents) :")
    for g in gros:
        print("  ", sorted(g, key=lambda x: -x[1])[:5])