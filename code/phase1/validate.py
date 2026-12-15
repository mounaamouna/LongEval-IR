
import os
import glob
import pandas as pd


def validate_collection(
    corpus_glob: str,
    qrels_path: str | None = None,
    sample_read_trec=None
) -> dict:

    files = sorted(glob.glob(corpus_glob))

    report = {
        "files_found": len(files),
        "sample_files": files[:3],
        "qrels_exists": bool(qrels_path and os.path.isfile(qrels_path)),
        "readable_docs_checked": 0,
        "empty_docno_count": 0,
        "empty_text_count": 0,
        "valid": False,
        "errors": [],
    }

    # 1. Vérifier si les fichiers existent
    if not files:
        report["errors"].append(
            f"Aucun fichier trouvé pour le motif : {corpus_glob}"
        )
        return report

    # 2. Éliminer les fichiers de taille nulle
    non_empty_files = [
        f for f in files if os.path.getsize(f) > 0
    ]

    if not non_empty_files:
        report["errors"].append(
            "Tous les fichiers trouvés sont vides (0 octet)."
        )
        return report

    # 3. Vérifier l'existence du fichier Qrels
    if qrels_path is not None and not os.path.isfile(qrels_path):
        report["errors"].append(
            f"Fichier qrels introuvable : {qrels_path}"
        )

    # 4. Lire et vérifier tous les documents TREC
    if sample_read_trec is not None:

        for docno, text in sample_read_trec(
            non_empty_files,
            max_docs=None
        ):
            report["readable_docs_checked"] += 1

            if not docno or not str(docno).strip():
                report["empty_docno_count"] += 1

            if not text or not str(text).strip():
                report["empty_text_count"] += 1

        if report["readable_docs_checked"] == 0:
            report["errors"].append(
                "Aucun document TREC extrait (vérifier les balises)."
            )

        if report["empty_docno_count"] > 0:
            report["errors"].append(
                f"{report['empty_docno_count']} document(s) avec DOCNO vide."
            )

    # 5. Résultat final de la validation
    report["valid"] = (
        len(report["errors"]) == 0
        and report["files_found"] > 0
    )

    return report


def load_qrels_df(qrels_path: str) -> pd.DataFrame:

    df = pd.read_csv(
        qrels_path,
        sep=r"\s+",
        header=None,
        dtype=str
    )

    if df.shape[1] >= 4:
        df = df.iloc[:, :4]
        df.columns = ["qid", "iter", "docno", "rel"]

    elif df.shape[1] == 3:
        df.columns = ["qid", "docno", "rel"]

    else:
        raise ValueError(
            f"Format de qrels inattendu ({df.shape[1]} colonnes) "
            f"dans {qrels_path}"
        )

    df["docno"] = df["docno"].str.strip()

    df["rel"] = pd.to_numeric(
        df["rel"],
        errors="coerce"
    ).fillna(0).astype(int)

    return df


def check_docno_qrels_consistency(docnos, qrels_path: str) -> dict:

    qrels_df = load_qrels_df(qrels_path)

    corpus_set = {
        str(d).strip()
        for d in docnos
        if d is not None and str(d).strip()
    }

    qrels_set = set(qrels_df["docno"].dropna())

    overlap = corpus_set & qrels_set

    missing_in_corpus = qrels_set - corpus_set

    return {
        "corpus_unique_docnos": len(corpus_set),
        "qrels_unique_docnos": len(qrels_set),
        "matched_docnos": len(overlap),
        "qrels_docnos_missing_from_corpus": len(missing_in_corpus),
        "coverage_ratio_on_qrels": round(
            len(overlap) / max(len(qrels_set), 1),
            4
        ),
        "sample_missing_docnos": sorted(
            list(missing_in_corpus)
        )[:10],
    }
