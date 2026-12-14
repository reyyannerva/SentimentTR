"""G09.1: sıralı (ordinal), hiyerarşik, beş yıldız, anlamsal ve hibrit modeller + aşırı uyum analizi.

Yalnızca train/validation kullanılır; test metni hiçbir aşamada okunmaz. Yıldız puanı yalnızca
eğitim hedefi (beş yıldız/ordinal yardımcı görev), çelişki bayrakları yalnızca analiz amaçlıdır;
hiçbiri tahmin girdisi değildir.

Fazlar:
  benchmark  Dondurulmuş kodlayıcının 800 eğitim metniyle hız/bellek ölçümü (tam kodlamadan önce).
  encode     Train ve validation gömmelerinin parça parça D: önbelleğine yazılması.
  run        Deneyler, grup-ayrık CV, füzyon ağırlığı (OOF), öğrenme eğrileri, seçim ve paket.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from sentimenttr import config
from sentimenttr.dataset import SENTIMENT_LABELS
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.features import CombinedVectorizer, build_vectorizer, REPRESENTATION_PARAMS
from sentimenttr.inference import MODEL_FILENAME, SentimentModel
from sentimenttr.models import (
    LABELS,
    DenseMLPClassifier,
    FiveStarClassifier,
    ScoreEnsemble,
    ScoreFusionModel,
    decision_scores,
    make_estimator,
    predict_from_scores,
)
from sentimenttr.optimization import (
    SMOKE_TEXTS,
    Workspace,
    _dependency_versions,
    _resources,
    _spec_label,
    _write_json,
    fast_macro_f1,
    fit_reliability,
    label_index,
    rep_key,
    reliability_report,
    select_best,
)
from sentimenttr.semantic import (
    EmbeddingScaler,
    HybridVectorizer,
    SemanticEncoder,
    cached_embeddings,
    configure_model_cache,
)
from sentimenttr.training import (
    EXPECTED_ASSIGNMENT_FINGERPRINT,
    THREAD_LIMIT,
    _fit_with_warnings,
    load_development_data,
    verify_frozen_split,
)

G09_BUNDLE = config.MODELS_DIR / "g09" / MODEL_FILENAME
OUTPUT_DIR = config.MODELS_DIR / "g091"
CV_FOLDS = 3
FUSION_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)
LEARNING_FRACTIONS = (0.1, 0.25, 0.5, 1.0)
BENCHMARK_SIZE = 800

# Daha düşük karmaşıklıklı sözcüksel blok alternatifleri (aşırı uyum azaltma).
REPRESENTATION_PARAMS["word_df3"] = {**REPRESENTATION_PARAMS["word"], "min_df": 3}
REPRESENTATION_PARAMS["char_df3"] = {**REPRESENTATION_PARAMS["char"], "min_df": 3}

LEXICAL_LR = {"family": "lr", "C": 1.0, "class_weight_power": 0.5}
LEXICAL_SVC = {"family": "svc", "C": 0.05, "class_weight_power": 1.25}

EmbeddingProvider = Callable[[str, list[str], list[str]], np.ndarray]


def load_analysis_frame(connection: sqlite3.Connection) -> pd.DataFrame:
    """Yalnızca train/validation için yıldız (hedef) ve çelişki bayrakları (analiz)."""
    frame = pd.read_sql_query(
        "SELECT review_id, review_rating, sentiment_label, has_sentiment_conflict, split "
        "FROM gold_model_ready WHERE split IN ('train', 'validation') ORDER BY review_id",
        connection,
    )
    if frame["split"].eq("test").any():
        raise RuntimeError("Analiz çerçevesine test kaydı karıştı.")
    mapped = frame["review_rating"].map(SENTIMENT_LABELS)
    if not mapped.equals(frame["sentiment_label"]):
        raise RuntimeError("Yıldız puanı ile duygu etiketi eşlemesi tutarsız.")
    return frame


def default_embedding_provider(progress=print) -> EmbeddingProvider:
    encoder = SemanticEncoder()

    def provide(name: str, ids: list[str], texts: list[str]) -> np.ndarray:
        return cached_embeddings(encoder, name, ids, texts, progress=progress)

    provide.encoder = encoder  # type: ignore[attr-defined]
    return provide


# --------------------------------------------------------------------------------------------
# Grup-ayrık CV (her katta TF-IDF ve gömme ölçekleyici yeniden fit edilir)
# --------------------------------------------------------------------------------------------


def _fold_blocks(names, texts, emb, fit_idx, held_idx):
    blocks = {}
    for name in names:
        if name == "e5":
            scaler = EmbeddingScaler().fit(emb[fit_idx])
            blocks[name] = (scaler.transform(emb[fit_idx]), scaler.transform(emb[held_idx]))
        else:
            vectorizer = build_vectorizer(name).fit(texts[fit_idx].tolist())
            blocks[name] = (vectorizer.transform(texts[fit_idx].tolist()), vectorizer.transform(texts[held_idx].tolist()))
    return blocks


def _stack(blocks, rep, part):
    pieces = [blocks[name][part] * np.float32(weight) if weight != 1.0 else blocks[name][part] for name, weight in rep]
    return pieces[0].tocsr() if len(pieces) == 1 else sparse.hstack(pieces, format="csr", dtype=np.float32)


def _fit_candidate(kind: str, spec, x, y, ratings, seed):
    if kind == "ensemble":
        members = [make_estimator(s, y, seed).fit(x, y) for s in spec["members"]]
        return ScoreEnsemble.from_training(members, x)
    if kind == "fivestar":
        return FiveStarClassifier(C=spec["C"], class_weight_power=spec["class_weight_power"], random_state=seed).fit(x, ratings)
    if kind == "mlp":
        return _make_mlp(spec, seed).fit(x, y)
    return make_estimator(spec, y, seed).fit(x, y)


def _make_mlp(spec, seed):
    return DenseMLPClassifier(hidden=spec["hidden"], alpha=spec["alpha"], random_state=seed)


def group_cv_many(ws: Workspace, candidates: list[dict[str, Any]], emb_train: np.ndarray, ratings: np.ndarray,
                  folds: int = CV_FOLDS, progress=print) -> dict[str, dict[str, Any]]:
    """Kat dışta, aday içte döner: her katta bloklar bir kez fit edilir, tüm adaylarda kullanılır."""
    texts = np.array(ws.train_texts, dtype=object)
    names = sorted({name for c in candidates for name, _ in c["rep"]})
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=ws.seed)
    out = {c["id"]: {"oof": np.zeros((len(texts), 3)), "fit_stats": [], "folds": []} for c in candidates}
    fold_indices = []
    for fold, (fit_idx, held_idx) in enumerate(splitter.split(texts, ws.y_train, groups=ws.groups)):
        if set(ws.groups[fit_idx]) & set(ws.groups[held_idx]):
            raise RuntimeError("CV katlarında text_group_id sızıntısı.")
        fold_indices.append(held_idx)
        blocks = _fold_blocks(names, texts, emb_train, fit_idx, held_idx)
        for c in candidates:
            x_fit, x_held = _stack(blocks, c["rep"], 0), _stack(blocks, c["rep"], 1)
            model = _fit_candidate(c["kind"], c["spec"], x_fit, ws.y_train[fit_idx], ratings[fit_idx], ws.seed)
            scores = decision_scores(model, x_held)
            fit_scores = decision_scores(model, x_fit)
            out[c["id"]]["oof"][held_idx] = scores
            out[c["id"]]["fit_stats"].append((float(fit_scores.mean()), float(fit_scores.std() + 1e-9)))
            fit_metrics = evaluate_predictions(list(ws.y_train[fit_idx]), list(predict_from_scores(fit_scores)))
            held_metrics = evaluate_predictions(list(ws.y_train[held_idx]), list(predict_from_scores(scores)))
            out[c["id"]]["folds"].append(_fold_summary(fold, fit_idx, held_idx, fit_metrics, held_metrics))
            progress(f"    CV {c['id']} kat {fold + 1}/{folds}: macro-F1 {held_metrics['macro_f1']:.4f} (kat-eğitim {fit_metrics['macro_f1']:.4f})")
        del blocks
    for c in candidates:
        out[c["id"]]["fold_indices"] = fold_indices
        out[c["id"]].update(_cv_aggregate(out[c["id"]]["folds"]))
    return out


def _fold_summary(fold, fit_idx, held_idx, fit_metrics, held_metrics):
    return {
        "fold": fold,
        "fit_records": int(len(fit_idx)),
        "held_out_records": int(len(held_idx)),
        "fit_macro_f1": fit_metrics["macro_f1"],
        "accuracy": held_metrics["accuracy"],
        "macro_f1": held_metrics["macro_f1"],
        "per_class_f1": {c: held_metrics["per_class"][c]["f1"] for c in CLASS_ORDER},
    }


def _cv_aggregate(folds):
    macro = np.array([f["macro_f1"] for f in folds])
    fit_macro = np.array([f["fit_macro_f1"] for f in folds])
    return {
        "macro_f1_mean": round(float(macro.mean()), 4),
        "macro_f1_std": round(float(macro.std(ddof=1)), 4) if len(macro) > 1 else 0.0,
        "fit_macro_f1_mean": round(float(fit_macro.mean()), 4),
        "cv_gap_macro_f1": round(float(fit_macro.mean() - macro.mean()), 4),
        "per_class_f1": {
            c: {
                "mean": round(float(np.mean([f["per_class_f1"][c] for f in folds])), 4),
                "std": round(float(np.std([f["per_class_f1"][c] for f in folds], ddof=1)), 4) if len(folds) > 1 else 0.0,
            }
            for c in CLASS_ORDER
        },
    }


def fuse_oof(lexical: dict, semantic: dict, y_train, grid=FUSION_GRID) -> tuple[float, dict[str, Any]]:
    """Füzyon ağırlığını yalnızca eğitim OOF skorlarıyla seçer; kat istatistikleri kat-eğitiminden."""
    y_idx = label_index(y_train)
    fused_by_w = {}
    for w in grid:
        fused = np.zeros_like(lexical["oof"])
        for k, held in enumerate(lexical["fold_indices"]):
            (lm, ls), (sm, ss) = lexical["fit_stats"][k], semantic["fit_stats"][k]
            fused[held] = (1 - w) * (lexical["oof"][held] - lm) / ls + w * (semantic["oof"][held] - sm) / ss
        fused_by_w[float(w)] = fused
    scores = {w: fast_macro_f1(y_idx, np.argmax(f, axis=1)) for w, f in fused_by_w.items()}
    best_w = max(scores, key=lambda w: (round(scores[w], 10), -w))  # eşitlikte daha az anlamsal ağırlık
    fused = fused_by_w[best_w]
    folds = []
    for k, held in enumerate(lexical["fold_indices"]):
        metrics = evaluate_predictions(list(y_train[held]), list(LABELS[np.argmax(fused[held], axis=1)]))
        folds.append({"fold": k, "fit_records": None, "held_out_records": int(len(held)), "fit_macro_f1": float("nan"),
                      "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                      "per_class_f1": {c: metrics["per_class"][c]["f1"] for c in CLASS_ORDER}})
    summary = _cv_aggregate(folds)
    summary.pop("fit_macro_f1_mean"), summary.pop("cv_gap_macro_f1")
    return best_w, {"oof": fused, "folds": folds, "oof_macro_by_weight": {str(w): round(s, 4) for w, s in scores.items()}, **summary}


# --------------------------------------------------------------------------------------------
# Öğrenme eğrileri (eğitim içi, grup-ayrık; her alt kümede dönüşümler yeniden fit edilir)
# --------------------------------------------------------------------------------------------


def learning_curve(ws: Workspace, candidate: dict[str, Any], emb_train, ratings, fractions=LEARNING_FRACTIONS, progress=print):
    texts = np.array(ws.train_texts, dtype=object)
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=ws.seed)
    fit_pool, held_idx = next(iter(splitter.split(texts, ws.y_train, groups=ws.groups)))
    # Grupları ilk etiketlerine göre katmanlayıp her katmandan aynı oranda örnekle (grup bütünlüğü korunur).
    pool = pd.DataFrame({"g": ws.groups[fit_pool], "y": ws.y_train[fit_pool]}).drop_duplicates("g")
    rng = np.random.default_rng(ws.seed)
    strata = {label: rng.permutation(frame["g"].to_numpy()) for label, frame in pool.groupby("y")}
    names = sorted({name for name, _ in candidate["rep"]})
    points = []
    for fraction in fractions:
        chosen = set()
        for groups in strata.values():
            chosen.update(groups[: max(1, int(round(len(groups) * fraction)))])
        fit_idx = fit_pool[np.isin(ws.groups[fit_pool], list(chosen))]
        blocks = _fold_blocks(names, texts, emb_train, fit_idx, held_idx)
        x_fit, x_held = _stack(blocks, candidate["rep"], 0), _stack(blocks, candidate["rep"], 1)
        model = _fit_candidate(candidate["kind"], candidate["spec"], x_fit, ws.y_train[fit_idx], ratings[fit_idx], ws.seed)
        fit_m = evaluate_predictions(list(ws.y_train[fit_idx]), list(predict_from_scores(decision_scores(model, x_fit))))
        held_m = evaluate_predictions(list(ws.y_train[held_idx]), list(predict_from_scores(decision_scores(model, x_held))))
        points.append({
            "fraction": fraction, "fit_records": int(len(fit_idx)), "held_out_records": int(len(held_idx)),
            "train_macro_f1": fit_m["macro_f1"], "held_out_macro_f1": held_m["macro_f1"],
            "gap_macro_f1": round(fit_m["macro_f1"] - held_m["macro_f1"], 4),
            "held_out_neutral_f1": held_m["per_class"]["Nötr"]["f1"],
        })
        progress(f"    Öğrenme eğrisi {candidate['id']} %{fraction * 100:.0f}: train {fit_m['macro_f1']:.4f} / held-out {held_m['macro_f1']:.4f}")
        del blocks
    return {"candidate": candidate["id"], "points": points}


# --------------------------------------------------------------------------------------------
# Çelişkili etiket ve gürültü tavanı analizi (veri değiştirilmez, yalnızca ölçülür)
# --------------------------------------------------------------------------------------------


def label_noise_analysis(ws: Workspace, analysis_train: pd.DataFrame, analysis_val: pd.DataFrame,
                         records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = pd.DataFrame({"g": ws.groups, "y": ws.y_train})
    counts = groups.groupby(["g", "y"]).size().unstack(fill_value=0)
    ceiling = float(counts.max(axis=1).sum() / len(groups))
    result = {
        "train_identical_text_accuracy_ceiling": round(ceiling, 6),
        "train_records_in_sentiment_conflict_groups": int(analysis_train["has_sentiment_conflict"].sum()),
        "validation_records_in_sentiment_conflict_groups": int(analysis_val["has_sentiment_conflict"].sum()),
        "by_candidate": {},
    }
    conflict = analysis_val["has_sentiment_conflict"].astype(bool).to_numpy()
    for record in records:
        scores = ws.val_scores[record["candidate_id"]]
        pred = predict_from_scores(scores, record["decision_rule"]["offsets"])
        result["by_candidate"][record["candidate_id"]] = {
            subset: {
                "records": int(mask.sum()),
                "accuracy": evaluate_predictions(list(ws.y_val[mask]), list(pred[mask]))["accuracy"],
                "macro_f1": evaluate_predictions(list(ws.y_val[mask]), list(pred[mask]))["macro_f1"],
            }
            for subset, mask in (("conflict_groups", conflict), ("non_conflict", ~conflict))
            if mask.any()
        }
    return result


# --------------------------------------------------------------------------------------------
# Ana koşu
# --------------------------------------------------------------------------------------------


def run_g091(
    *,
    database_path: Path | None = None,
    g09_bundle: Path | None = None,
    output_dir: Path | None = None,
    metrics_dir: Path | None = None,
    expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT,
    embedding_provider: EmbeddingProvider | None = None,
    encoder: SemanticEncoder | None = None,
    seed: int = config.RANDOM_SEED,
    budget: str = "full",
    progress=print,
) -> dict[str, Any]:
    started_total = time.perf_counter()
    resources = {"start": _resources()}
    database_path = database_path or config.DB_PATH
    output_dir = output_dir or OUTPUT_DIR
    metrics_dir = metrics_dir or config.METRICS_DIR
    if embedding_provider is None:
        embedding_provider = default_embedding_provider(progress)
        encoder = embedding_provider.encoder  # type: ignore[attr-defined]

    with sqlite3.connect(database_path) as connection:
        split_check = verify_frozen_split(connection, expected_fingerprint)
        data = load_development_data(connection)
        analysis = load_analysis_frame(connection)
    train, validation = data["train"], data["validation"]
    a_train = analysis[analysis["split"].eq("train")].set_index("review_id").loc[train["review_id"]].reset_index()
    a_val = analysis[analysis["split"].eq("validation")].set_index("review_id").loc[validation["review_id"]].reset_index()
    ratings_train = a_train["review_rating"].to_numpy(dtype=int)
    ws = Workspace(train, validation, seed, progress)
    ws.id_prefix = "G091"
    progress(f"Bölme doğrulandı ({split_check['assignment_fingerprint'][:12]}…); test metni okunmadı.")

    bundle = SentimentModel.load(g09_bundle or G09_BUNDLE)
    if bundle.metadata.get("assignment_fingerprint") != expected_fingerprint:
        raise RuntimeError("G09 paketi farklı bir bölmeye ait.")
    stage_log: dict[str, Any] = {}

    with threadpool_limits(limits=THREAD_LIMIT):
        for name, vectorizer, _ in bundle.vectorizer.blocks:
            ws.add_vectorizer(name, vectorizer, source="G09 paketi (yeniden fit edilmedi)")
        R = tuple((name, weight) for name, _, weight in bundle.vectorizer.blocks)
        ref_spec = {"family": "ensemble", "members": [LEXICAL_LR, LEXICAL_SVC], "member_ids": ["G09-035", "G09-043"]}
        _, x_val = ws.matrix(R)
        ref049 = ws._record(stage="G09 referans", rep=R, spec=ref_spec, model=bundle.classifier,
                            scores_val=decision_scores(bundle.classifier, x_val), train_seconds=0.0,
                            inference_seconds=0.0, reference="G09-049", note="G09 paketi, ofsetsiz",
                            convergence={"converged": True})
        ref050 = ws._record(stage="G09 referans", rep=R, spec=ref_spec, model=bundle.classifier,
                            scores_val=ws.val_scores["G09-049"], train_seconds=0.0, inference_seconds=0.0,
                            reference="G09-050", offsets=bundle.offsets, note="G09 seçilen (ofsetli)",
                            convergence={"converged": True})

        # ORD: sıralı, hiyerarşik ve beş yıldız -------------------------------------------
        progress("ORD: sıralı / hiyerarşik / beş yıldız (doğrudan 3 sınıfa karşı)")
        powers = (0.5, 1.0) if budget == "full" else (0.5,)
        ordinal_inconsistency = {}
        for power in powers:
            for family in ("ordinal", "hierarchical"):
                record = ws.evaluate("ORD", R, {"family": family, "C": 1.0, "class_weight_power": power})
                if family == "ordinal":
                    x_train, x_v = ws.matrix(R)
                    model = ws.models[record["candidate_id"]]
                    ordinal_inconsistency[record["candidate_id"]] = {
                        "train": round(model.inconsistency_rate(x_train), 6),
                        "validation": round(model.inconsistency_rate(x_v), 6),
                    }
            spec = {"family": "fivestar", "C": 1.0, "class_weight_power": power}
            x_train, x_v = ws.matrix(R)
            model, conv, secs = _fit_with_warnings(FiveStarClassifier(C=1.0, class_weight_power=power, random_state=seed), x_train, ratings_train)
            t0 = time.perf_counter()
            scores = decision_scores(model, x_v)
            record = ws._record(stage="ORD", rep=R, spec=spec, model=model, scores_val=scores, train_seconds=secs,
                                inference_seconds=time.perf_counter() - t0, note="Yıldız yalnızca hedef",
                                convergence={"initial_warnings": conv, "retried_with_max_iter": None, "final_warnings": conv, "converged": not conv})
            star_val = model.predict_stars(x_v)
            record["five_star_validation"] = {
                "exact_star_accuracy": round(float(np.mean(star_val == a_val["review_rating"].to_numpy())), 6),
                "mean_absolute_star_error": round(float(np.mean(np.abs(star_val - a_val["review_rating"].to_numpy()))), 6),
            }
        stage_log["ORD"] = {"ordinal_boundary_inconsistency_rate": ordinal_inconsistency}

        # REG: düzenlileştirme ve karmaşıklık azaltma ---------------------------------------
        progress("REG: daha güçlü düzenlileştirme ve daha az özellik")
        reg_ids = []
        if budget == "full":
            reg_ids.append(ws.evaluate("REG", R, {"family": "lr", "C": 0.25, "class_weight_power": 0.5})["candidate_id"])
            for name in ("word_df3", "char_df3"):
                ws.add_vectorizer(name)
            R3 = (("word_df3", 0.5), ("char_df3", 1.0))
            lr3 = ws.evaluate("REG", R3, LEXICAL_LR)
            svc3 = ws.evaluate("REG", R3, LEXICAL_SVC)
            ens3 = ws.evaluate_ensemble("REG", R3, [lr3["candidate_id"], svc3["candidate_id"]])
            reg_ids += [lr3["candidate_id"], svc3["candidate_id"], ens3["candidate_id"]]
            for name in ("word_df3", "char_df3"):
                ws.block_matrices.pop(name, None)
            ws.matrices.pop(rep_key(R3), None)
        stage_log["REG"] = {"candidates": reg_ids}

        # SEM: dondurulmuş anlamsal gömmeler -------------------------------------------------
        progress("SEM: anlamsal gömmeler (dondurulmuş kodlayıcı, önbellekten)")
        t0 = time.perf_counter()
        emb_train = embedding_provider("train", train["review_id"].tolist(), ws.train_texts)
        emb_val = embedding_provider("validation", validation["review_id"].tolist(), ws.val_texts)
        encode_seconds = time.perf_counter() - t0
        scaler = EmbeddingScaler().fit(emb_train)
        ws.block_matrices["e5"] = (scaler.transform(emb_train), scaler.transform(emb_val))
        ws.vectorizer_stats["e5"] = {"source": "dondurulmuş kodlayıcı + eğitimde fit edilen ölçekleyici",
                                     "dimension": int(emb_train.shape[1]), "load_or_encode_seconds": round(encode_seconds, 1)}
        E = (("e5", 1.0),)
        sem_grid = ((0.1, 0.5), (1.0, 0.5), (0.1, 1.0), (1.0, 1.0)) if budget == "full" else ((1.0, 0.5),)
        for c_value, power in sem_grid:
            ws.evaluate("SEM", E, {"family": "lr", "C": c_value, "class_weight_power": power})
        # MLP: erken durdurma + L2 ağırlık çürümesi (sklearn MLP dropout desteklemez).
        x_e_train, x_e_val = ws.matrix(E)
        mlp_spec = {"family": "mlp", "hidden": 128, "alpha": 1e-3}
        mlp, conv, secs = _fit_with_warnings(_make_mlp(mlp_spec, seed), x_e_train, ws.y_train)
        t1 = time.perf_counter()
        mlp_record = ws._record(stage="SEM", rep=E, spec=mlp_spec, model=mlp, scores_val=decision_scores(mlp, x_e_val),
                                train_seconds=secs, inference_seconds=time.perf_counter() - t1,
                                note=f"Erken durdurma {mlp.n_iter_} epoch; sınıf ağırlığı yok",
                                convergence={"initial_warnings": conv, "retried_with_max_iter": None, "final_warnings": conv, "converged": not conv})
        best_sem = ws.best(lambda r: r["representation"] == "e5" and r["classifier"]["family"] == "lr")
        sem_spec = {k: best_sem["classifier"][k] for k in ("family", "C", "class_weight_power")}

        # FUS: özellik düzeyi füzyon ---------------------------------------------------------
        progress("FUS: sözcüksel + anlamsal özellik füzyonu")
        weights = (0.5, 1.0) if budget == "full" else (1.0,)
        for w in weights:
            ws.evaluate("FUS", R + (("e5", w),), LEXICAL_SVC)
        ws.evaluate("FUS", R + (("e5", 1.0),), LEXICAL_LR)
        for key in [k for k in ws.matrices if "+" in k and k not in (rep_key(R), rep_key(R + (("e5", 1.0),)))]:
            del ws.matrices[key]  # bellek baskısını azalt (gerekirse bloklardan yeniden kurulur)
        resources["after_validation_stages"] = _resources()

        # CV: en iyi yeni adaylar + füzyon bileşenleri -------------------------------------
        progress("CV: grup-ayrık 3 katlı CV (dönüşümler her katta yeniden fit edilir)")
        new_pool = [r for r in ws.records if not r["is_reference"]]
        first = select_best(new_pool)
        second = select_best([r for r in new_pool if r["candidate_id"] != first["candidate_id"]])
        cv_candidates = {
            "LEX": {"id": "LEX", "kind": "ensemble", "rep": R, "spec": ref_spec},
            "SEM": {"id": "SEM", "kind": "spec", "rep": E, "spec": sem_spec},
        }
        for record in (first, second):
            cv_candidates[record["candidate_id"]] = _cv_candidate(record)
        cv = group_cv_many(ws, list(cv_candidates.values()), emb_train, ratings_train, progress=progress)
        fusion_w, fusion_cv = fuse_oof(cv["LEX"], cv["SEM"], ws.y_train)
        progress(f"  OOF füzyon ağırlığı (anlamsal): {fusion_w}; OOF macro {fusion_cv['oof_macro_by_weight']}")

        # Skor füzyonu: validation'da bir kez ölçülür
        lex_model, sem_model = bundle.classifier, ws.models[best_sem["candidate_id"]]
        x_r_train, _ = ws.matrix(R)
        lex_train, sem_train = decision_scores(lex_model, x_r_train), decision_scores(sem_model, x_e_train)
        stats = {"lexical": (float(lex_train.mean()), float(lex_train.std() + 1e-9)),
                 "semantic": (float(sem_train.mean()), float(sem_train.std() + 1e-9))}
        fusion_model = ScoreFusionModel(lex_model, sem_model, ws.matrix(R)[0].shape[1], fusion_w, stats)
        RF = R + (("e5", 1.0),)
        _, x_rf_val = ws.matrix(RF)
        t2 = time.perf_counter()
        fusion_scores = fusion_model.decision_function(x_rf_val)
        fusion_record = ws._record(stage="FUS", rep=RF, spec={"family": "score_fusion", "semantic_weight": fusion_w,
                                   "lexical": "G09-049", "semantic": best_sem["candidate_id"]},
                                   model=fusion_model, scores_val=fusion_scores, train_seconds=0.0,
                                   inference_seconds=time.perf_counter() - t2,
                                   note="Ağırlık eğitim OOF ile seçildi", convergence={"converged": True})
        resources["after_cv"] = _resources()

        # Öğrenme eğrileri ------------------------------------------------------------------
        progress("Öğrenme eğrileri (eğitim içi, grup-ayrık)")
        curves = [learning_curve(ws, cv_candidates["LEX"], emb_train, ratings_train, progress=progress),
                  learning_curve(ws, cv_candidates["SEM"], emb_train, ratings_train, progress=progress)]
        if first["candidate_id"] not in ("LEX", "SEM") and first["representation"] not in (rep_key(R), "e5"):
            curves.append(learning_curve(ws, cv_candidates[first["candidate_id"]], emb_train, ratings_train, progress=progress))

    # CV sonuçlarını kayıtlara bağla ve seçim -------------------------------------------------
    cv_by_record = {first["candidate_id"]: cv[first["candidate_id"]], second["candidate_id"]: cv[second["candidate_id"]],
                    fusion_record["candidate_id"]: fusion_cv, best_sem["candidate_id"]: cv["SEM"]}
    g09 = json.loads((config.METRICS_DIR / "optimization_experiments.json").read_text(encoding="utf-8")) if (config.METRICS_DIR / "optimization_experiments.json").exists() else None
    pool = [ws.get(i) for i in cv_by_record] + [ref049, ref050]
    selected = select_best(pool)
    progress(f"Seçilen (CV'den geçen adaylar + G09 referansları): {selected['candidate_id']}")

    # Paket: en iyi yeni aday her durumda ayrı kaydedilir -----------------------------------
    best_new = select_best([ws.get(i) for i in cv_by_record])
    artifact = _save_bundle(ws, best_new, cv_by_record[best_new["candidate_id"]], bundle, scaler, encoder,
                            output_dir, split_check, R)

    noise = label_noise_analysis(ws, a_train, a_val, [ref049, ref050, best_new] + ([selected] if selected is not best_new and not selected["is_reference"] else []))
    total_seconds = round(time.perf_counter() - started_total, 1)
    resources["end"] = _resources()
    cv_public = {cid: {k: v for k, v in res.items() if k not in ("oof", "fit_stats", "fold_indices")} for cid, res in cv_by_record.items()}
    cv_public["LEX (G09-049 yapılandırması)"] = {k: v for k, v in cv["LEX"].items() if k not in ("oof", "fit_stats", "fold_indices")}
    report = {
        "pipeline": "SentimentTR G09.1 advanced experiments",
        "evaluation_partition": "validation",
        "test_partition_accessed": False,
        "split": split_check,
        "random_seed": seed,
        "budget": budget,
        "semantic_model": encoder.describe() if encoder else None,
        "candidate_count": {"new": len([r for r in ws.records if not r["is_reference"]]), "references": 2},
        "stages": stage_log,
        "representations": ws.vectorizer_stats,
        "experiments": ws.records,
        "cross_validation": cv_public,
        "fusion": {"semantic_weight": fusion_w, "selected_on": "eğitim OOF (grup-ayrık)", "oof_macro_by_weight": fusion_cv["oof_macro_by_weight"]},
        "learning_curves": curves,
        "label_noise": noise,
        "mlp_early_stopping_epochs": int(mlp.n_iter_),
        "selected_candidate_id": selected["candidate_id"],
        "best_new_candidate_id": best_new["candidate_id"],
        "g09_reference_cv": (g09 or {}).get("cross_validation"),
        "artifact": artifact,
        "resources": resources,
        "total_seconds": total_seconds,
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    _write_json(metrics_dir / "advanced_experiments.json", report)
    from sentimenttr.optimization import _comparison_frame

    _comparison_frame(ws.records).to_csv(metrics_dir / "advanced_comparison.csv", index=False, encoding="utf-8", lineterminator="\n")
    progress(f"G09.1 tamamlandı: {report['candidate_count']['new']} yeni aday; toplam {total_seconds} sn.")
    return report


def _cv_candidate(record: dict[str, Any]) -> dict[str, Any]:
    rep = tuple((b["name"], b["weight"]) for b in record["representation_blocks"])
    family = record["classifier"]["family"]
    kind = {"ensemble": "ensemble", "fivestar": "fivestar", "mlp": "mlp"}.get(family, "spec")
    if family == "score_fusion":
        raise ValueError("Skor füzyonu CV'si ayrı hesaplanır.")
    return {"id": record["candidate_id"], "kind": kind, "rep": rep, "spec": record["classifier"]}


def _save_bundle(ws, record, cv_result, g09_bundle, scaler, encoder, output_dir, split_check, R) -> dict[str, Any]:
    rep = tuple((b["name"], b["weight"]) for b in record["representation_blocks"])
    lexical_blocks = [(n, w) for n, w in rep if n != "e5"]
    lexical = CombinedVectorizer([(n, ws.vectorizers[n], w) for n, w in lexical_blocks]) if lexical_blocks else None
    semantic_weight = next((w for n, w in rep if n == "e5"), None)
    if semantic_weight is not None:
        vectorizer = HybridVectorizer(lexical, encoder, scaler, semantic_weight)
    else:
        vectorizer = lexical
    calibrator = fit_reliability(cv_result["oof"], ws.y_train, record["decision_rule"]["offsets"] or {})
    model = SentimentModel(vectorizer, ws.models[record["candidate_id"]], record["decision_rule"]["offsets"], calibrator, {
        "project": "SentimentTR", "task": "G09.1", "candidate_id": record["candidate_id"],
        "assignment_fingerprint": split_check["assignment_fingerprint"], "class_order": list(CLASS_ORDER),
        "representation": rep_key(rep), "classifier": record["classifier"],
        "semantic_model": encoder.describe() if (encoder and semantic_weight is not None) else None,
    })
    if semantic_weight is None or encoder is not None:
        expected = predict_from_scores(ws.val_scores[record["candidate_id"]], record["decision_rule"]["offsets"])
        sample = slice(0, 2000)
        if not np.array_equal(model.predict_labels(ws.val_texts[sample]), expected[sample]):
            raise RuntimeError("G09.1 paketi arama sonucunu yeniden üretmiyor.")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / MODEL_FILENAME
    size = model.save(path)
    t0 = time.perf_counter()
    loaded = SentimentModel.load(path)
    load_seconds = time.perf_counter() - t0
    loaded.predict(["ısınma"])
    latencies = []
    for _ in range(20):
        t1 = time.perf_counter()
        loaded.predict([SMOKE_TEXTS[0][1]])
        latencies.append(time.perf_counter() - t1)
    smoke = [{"category": c, "text": t, **{k: o[k] for k in ("valid", "label", "confidence_level", "estimated_reliability", "message")}}
             for (c, t), o in zip(SMOKE_TEXTS, loaded.predict([t for _, t in SMOKE_TEXTS]))]
    reliability = None
    if semantic_weight is None:
        _, x_val = ws.matrix(rep)
        reliability = reliability_report(calibrator, ws.val_scores[record["candidate_id"]], ws.y_val,
                                         record["decision_rule"]["offsets"], np.asarray(x_val.getnnz(axis=1)).ravel())
    return {
        "candidate_id": record["candidate_id"],
        "path": str(path.relative_to(config.PROJECT_ROOT)) if path.is_relative_to(config.PROJECT_ROOT) else path.name,
        "bytes": size,
        "load_seconds": round(load_seconds, 3),
        "single_prediction_ms_median": round(float(np.median(latencies)) * 1000, 2),
        "smoke_tests": smoke,
        "reliability_validation": reliability,
        "dependencies": _dependency_versions(),
    }


# --------------------------------------------------------------------------------------------
# Kodlayıcı ölçümü ve kodlama fazları
# --------------------------------------------------------------------------------------------


def run_benchmark(progress=print) -> dict[str, Any]:
    import psutil

    configure_model_cache()
    with sqlite3.connect(config.DB_PATH) as connection:
        verify_frozen_split(connection)
        data = load_development_data(connection, ("train",))
    texts = data["train"]["clean_text"].tolist()
    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = [texts[i] for i in rng.choice(len(texts), BENCHMARK_SIZE, replace=False)]
    process = psutil.Process()
    before = process.memory_info().rss
    t0 = time.perf_counter()
    encoder = SemanticEncoder().load()
    load_seconds = time.perf_counter() - t0
    after_load = process.memory_info().rss
    encoder.encode(sample[:64])  # ısınma
    t1 = time.perf_counter()
    vectors = encoder.encode(sample)
    seconds = time.perf_counter() - t1
    rate = BENCHMARK_SIZE / seconds
    total = 74409 + 15949
    result = {
        "model": encoder.describe(),
        "sample_size": BENCHMARK_SIZE,
        "model_load_seconds": round(load_seconds, 2),
        "rss_increase_after_load_mib": round((after_load - before) / 2**20, 1),
        "peak_rss_mib": round(process.memory_info().rss / 2**20, 1),
        "throughput_texts_per_second": round(rate, 1),
        "estimated_full_train_validation_minutes": round(total / rate / 60, 1),
        "embedding_norm_mean": round(float(np.linalg.norm(vectors, axis=1).mean()), 4),
        "system_available_mib": round(psutil.virtual_memory().available / 2**20, 1),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUTPUT_DIR / "benchmark.json", result)
    progress(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def run_encode(progress=print) -> None:
    configure_model_cache()
    with sqlite3.connect(config.DB_PATH) as connection:
        verify_frozen_split(connection)
        data = load_development_data(connection)
    provider = default_embedding_provider(progress)
    for name in ("train", "validation"):
        provider(name, data[name]["review_id"].tolist(), data[name]["clean_text"].tolist())
    progress("Kodlama tamamlandı.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR G09.1 ileri deneyler (yalnızca train/validation).")
    parser.add_argument("--phase", choices=("benchmark", "encode", "run"), default="run")
    args = parser.parse_args(argv)
    configure_model_cache()
    try:
        if args.phase == "benchmark":
            run_benchmark(progress=lambda m: print(m, flush=True))
        elif args.phase == "encode":
            run_encode(progress=lambda m: print(m, flush=True))
        else:
            run_g091(progress=lambda m: print(m, flush=True))
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as error:
        print(f"G09.1 başarısız: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
