"""
Indexation de LongEval (FR) avec PyTerrier, prétraitement fait en Python (« approche B »).

Principe : le prétraitement (spaCy + mots vides + Snowball) est fait ICI, en Python, avec la
fonction preprocess_text du dossier phase1. Terrier reçoit des termes déjà prêts et ne fait
ni racinisation ni suppression de mots vides (stemmer=None, stopwords=None). Les requêtes
devront passer par la même fonction avant d'être envoyées à Terrier.

Utilisation (depuis le dossier scripts) :
  python build_index.py --corpus "<dossier Trec>" --out index_test --limit-files 2 --workers 4   # test
  python build_index.py --corpus "<dossier Trec>" --out D:\\projet_ri\\longeval_french_index --workers 4

Sorties :
  <out>/                 l'index Terrier
  <out>_stats.txt        durée, configuration, versions, statistiques de l'index
  <out>_docs_vides.txt   documents sans aucun terme après prétraitement (non indexés)
"""
import argparse
import glob
import gzip
import os
import platform
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# preprocessing.py est dans ../phase1, relativement à ce script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
from preprocessing import preprocess_text  # noqa: E402

DOC_RE = re.compile(r"<DOC>(.*?)</DOC>", re.S)
DOCNO_RE = re.compile(r"<DOCNO>\s*(.*?)\s*</DOCNO>", re.S)
TEXT_RE = re.compile(r"<TEXT>(.*?)</TEXT>", re.S)
DROP_RE = re.compile(r"<DOCNO>.*?</DOCNO>|<DOCID>.*?</DOCID>", re.S)
TAG_RE = re.compile(r"<[^>]+>")


def prep(text):
    """Même prétraitement que pour les requêtes, avec racinisation."""
    return " ".join(preprocess_text(text, stem=True))


def process_file(path):
    """Lit un fichier TREC et renvoie [(docno, texte_prétraité, avait_une_balise_TEXT), ...]."""
    opener = gzip.open if path.endswith(".gz") else open
    # errors="ignore" : même lecture que read_trec (exploration), pour des résultats comparables
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    res = []
    for block in DOC_RE.findall(raw):
        m = DOCNO_RE.search(block)
        if not m:
            continue
        t = TEXT_RE.search(block)
        if t:
            texte, avec_balise = t.group(1), True
        else:
            # repli : tout le bloc sans DOCNO/DOCID (DOCID répète DOCNO, on l'ignore)
            texte, avec_balise = TAG_RE.sub(" ", DROP_RE.sub(" ", block)), False
        res.append((m.group(1), prep(texte), avec_balise))
    return res


def doc_iter(pool, files, stats):
    for i, docs in enumerate(pool.imap(process_file, files), 1):
        for docno, text, avec_balise in docs:
            if not avec_balise:
                stats["sans_text"] += 1
            if not text.strip():
                stats["empty"].append(docno)  # aucun terme : non indexé
                continue
            stats["n"] += 1
            yield {"docno": docno, "text": text}
        print(f"[{i}/{len(files)}] fichiers traités, {stats['n']:,} docs indexés "
              f"({time.time() - stats['t0']:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="dossier contenant les fichiers TREC")
    ap.add_argument("--out", required=True, help="dossier de l'index (ne doit pas exister)")
    ap.add_argument("--workers", type=int,
                    default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                    help="nombre de processus pour le prétraitement")
    ap.add_argument("--limit-files", type=int, default=None, help="pour tester")
    ap.add_argument("--force", action="store_true", help="écraser un index existant")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if os.path.exists(out) and not args.force:
        sys.exit(f"Le dossier {out} existe déjà. Choisis un autre nom, "
                 f"ou ajoute --force pour l'écraser.")

    files = sorted(p for p in glob.glob(os.path.join(args.corpus, "**", "*"), recursive=True)
                   if os.path.isfile(p))
    if args.limit_files:
        files = files[: args.limit_files]
    print(f"{len(files)} fichiers, {args.workers} processus")

    # IMPORTANT : créer le Pool AVANT de démarrer la JVM (fork après JVM = plantages)
    pool = Pool(args.workers)

    import pyterrier as pt
    try:
        pt.java.init()          # PyTerrier >= 0.11
    except AttributeError:
        if not pt.started():
            pt.init()           # anciennes versions

    indexer = pt.IterDictIndexer(
        out,
        meta={"docno": 40},     # on ne stocke pas le texte
        stemmer=None,           # déjà fait en Python
        stopwords=None,         # déjà fait en Python
        tokeniser="utf",        # UTFTokeniser : garde les accents (EnglishTokeniser les casserait)
        overwrite=True,
    )

    stats = {"n": 0, "empty": [], "sans_text": 0, "t0": time.time()}
    index_ref = indexer.index(doc_iter(pool, files, stats))
    duree = time.time() - stats["t0"]
    pool.close()
    pool.join()

    index = pt.IndexFactory.of(index_ref)
    total_vu = stats["n"] + len(stats["empty"])
    rapport = (
        f"Dossier de l'index : {out}\n"
        f"Fichiers lus : {len(files)} | processus : {args.workers}\n"
        f"Durée : {duree:.0f} s ({duree / 60:.1f} min)\n"
        f"Prétraitement : Python (preprocess_text, stem=True) ; Terrier : tokeniser=utf, "
        f"stemmer=None, stopwords=None\n"
        f"Python {platform.python_version()} | PyTerrier {pt.__version__}\n\n"
        f"Documents lus : {total_vu:,}\n"
        f"Documents indexés : {stats['n']:,}\n"
        f"Documents sans aucun terme (non indexés) : {len(stats['empty']):,}\n"
        f"Documents sans balise <TEXT> (repli utilisé) : {stats['sans_text']:,}\n\n"
        f"{index.getCollectionStatistics().toString()}\n"
    )
    print(rapport)
    with open(out + "_stats.txt", "w", encoding="utf-8") as f:
        f.write(rapport)
    with open(out + "_docs_vides.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(stats["empty"]))


if __name__ == "__main__":
    main()