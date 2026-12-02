"""Sprint 4 (HU-08): Cálculo de métricas (Kappa, F1, IMf 0.20, Fitness, Precision) y Wilcoxon."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py
from scipy.stats import shapiro, wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

from src.schemas import ActivityType, EventRecord, ThreadSegmentationOutput


def compute_inter_rater_kappa(
    annotator_a_csv: Path,
    annotator_b_csv: Path,
) -> dict[str, float]:
    """Calcula Kappa de Cohen sobre doble anotación independiente (Anexo A3.4)."""
    df_a = pd.read_csv(annotator_a_csv)
    df_b = pd.read_csv(annotator_b_csv)
    merged = df_a.merge(df_b, on=["hilo_id", "msg_idx"], suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("No hay filas coincidentes entre ambos anotadores.")

    kappa_seg = float(cohen_kappa_score(merged["inicio_caso_a"], merged["inicio_caso_b"]))
    kappa_act = float(cohen_kappa_score(merged["activity_real_a"], merged["activity_real_b"]))
    po_seg = float((merged["inicio_caso_a"] == merged["inicio_caso_b"]).mean())
    po_act = float((merged["activity_real_a"] == merged["activity_real_b"]).mean())
    return {
        "n_messages": int(len(merged)),
        "po_segmentation": round(po_seg, 4),
        "kappa_segmentation": round(kappa_seg, 4),
        "po_activity": round(po_act, 4),
        "kappa_activity": round(kappa_act, 4),
    }


def _segmentation_to_binary_flags(
    threads: list[dict],
    segmentations: dict[str, ThreadSegmentationOutput],
) -> list[int]:
    flags: list[int] = []
    for t in threads:
        tid = t["thread_id"]
        n_msgs = len(t["messages"])
        starts = {s.start_msg_idx for s in segmentations[tid].segments}
        for idx in range(n_msgs):
            flags.append(1 if idx in starts else 0)
    return flags


def _events_to_message_labels(
    threads: list[dict],
    events_by_thread: dict[str, list[EventRecord]],
) -> list[str]:
    labels: list[str] = []
    for t in threads:
        tid = t["thread_id"]
        msgs = t["messages"]
        ev_map = {e.msg_idx: e.activity.value for e in events_by_thread.get(tid, [])}
        thread_labels = [ev_map.get(m["msg_idx"], ActivityType.RUIDO.value) for m in msgs]

        # Si una intención de varios mensajes contiguos del mismo actor se consolidó en el último mensaje,
        # propagar esa actividad a los mensajes contiguos precedentes sin etiqueta propia (Anexo A3.2 regla c).
        for idx in range(len(msgs) - 1, 0, -1):
            cur_label = thread_labels[idx]
            if cur_label == ActivityType.RUIDO.value:
                continue
            prev_idx = idx - 1
            if (
                prev_idx not in ev_map
                and msgs[prev_idx]["resource"] == msgs[idx]["resource"]
                and thread_labels[prev_idx] == ActivityType.RUIDO.value
            ):
                # No propagar a saludos/emojis aislados
                txt_prev = msgs[prev_idx]["text"].strip().lower()
                if len(txt_prev) > 3 and txt_prev not in {"hola", "buenas", "gracias", "ok", "dale"}:
                    thread_labels[prev_idx] = cur_label

        labels.extend(thread_labels)
    return labels


def evaluate_extraction_sublog(
    threads: list[dict],
    gt_df: pd.DataFrame,
    pred_segs: dict[str, ThreadSegmentationOutput],
    pred_events_by_thread: dict[str, list[EventRecord]],
) -> tuple[float, float, int]:
    """Calcula F1 de segmentación (inicio_caso) y F1 macro de actividades frente al Ground Truth."""
    ordered_gt = gt_df.sort_values(by=["hilo_id", "msg_idx"]).reset_index(drop=True)
    y_true_seg = ordered_gt["inicio_caso"].astype(int).tolist()
    y_true_act = ordered_gt["activity_real"].astype(str).tolist()

    y_pred_seg = _segmentation_to_binary_flags(threads, pred_segs)
    y_pred_act = _events_to_message_labels(threads, pred_events_by_thread)

    if len(y_true_seg) != len(y_pred_seg) or len(y_true_act) != len(y_pred_act):
        raise ValueError("Desajuste de longitud entre Ground Truth y predicciones del sub-registro.")

    f1_seg = float(f1_score(y_true_seg, y_pred_seg, zero_division=0))
    f1_attr = float(f1_score(y_true_act, y_pred_act, average="macro", zero_division=0))
    n_cases_gt = int(ordered_gt["case_id_real"].nunique())
    return f1_seg, f1_attr, n_cases_gt


def evaluate_process_model_xes(xes_path: Path) -> tuple[float, float]:
    """Descubre modelo con IMf (0.20) en PM4Py y calcula Fitness por alineamientos y Precision."""
    log = pm4py.read_xes(str(xes_path))
    net, im, fm = pm4py.discover_petri_net_inductive(log, noise_threshold=0.20)
    fit_dict = pm4py.fitness_alignments(log, net, im, fm)
    fitness = float(fit_dict["log_fitness"])
    precision = float(pm4py.precision_alignments(log, net, im, fm))
    return fitness, precision


def save_petri_net_figure(xes_path: Path, output_png: Path) -> bool:
    """Guarda visualización de red de Petri descubierta con IMf (0.20) si Graphviz está disponible."""
    try:
        log = pm4py.read_xes(str(xes_path))
        net, im, fm = pm4py.discover_petri_net_inductive(log, noise_threshold=0.20)
        output_png.parent.mkdir(parents=True, exist_ok=True)
        pm4py.save_vis_petri_net(net, im, fm, str(output_png))
        return True
    except Exception:
        return False


def compute_descriptive_and_wilcoxon(df_metrics: pd.DataFrame) -> dict:
    """Calcula estadísticos descriptivos, Shapiro-Wilk, Wilcoxon pareado unilateral y r=Z/sqrt(n)."""
    pairs = [
        ("HE1", "f1_seg", "F1-score segmentación de casos"),
        ("HE2", "f1_attr", "F1-score extracción de atributos"),
        ("HE3", "fitness", "Coeficiente de ajuste (Fitness)"),
        ("HE4", "precision", "Coeficiente de precisión (Precision)"),
    ]
    n = len(df_metrics)
    summary: dict = {"n_sublogs": int(n), "hypotheses": {}}

    for hyp, col, label in pairs:
        gc = df_metrics[f"{col}_gc"].to_numpy(dtype=float)
        ge = df_metrics[f"{col}_ge"].to_numpy(dtype=float)
        diff = ge - gc

        w_shapiro, p_shapiro = shapiro(diff) if n >= 3 else (float("nan"), float("nan"))
        w_stat, p_wilcoxon = wilcoxon(ge, gc, alternative="greater", zero_method="wilcox")

        # Aproximación normal Z para tamaño del efecto r = Z / sqrt(n)
        pos_ranks = int(np.sum(diff > 0))
        mu_w = n * (n + 1) / 4.0
        sigma_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z_val = (w_stat - mu_w) / sigma_w if sigma_w > 0 else 0.0
        r_effect = z_val / math.sqrt(n) if n > 0 else 0.0

        def _stats(arr: np.ndarray) -> dict[str, float]:
            q75, q25 = np.percentile(arr, [75, 25])
            return {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
                "median": round(float(np.median(arr)), 4),
                "iqr": round(float(q75 - q25), 4),
                "min": round(float(np.min(arr)), 4),
                "max": round(float(np.max(arr)), 4),
            }

        summary["hypotheses"][hyp] = {
            "label": label,
            "gc": _stats(gc),
            "ge": _stats(ge),
            "shapiro_W": round(float(w_shapiro), 4),
            "shapiro_p": round(float(p_shapiro), 4),
            "normal": bool(p_shapiro >= 0.05),
            "positive_ranks": f"{pos_ranks} / {n}",
            "wilcoxon_W": round(float(w_stat), 4),
            "wilcoxon_Z": round(float(z_val), 4),
            "wilcoxon_p": float(p_wilcoxon),
            "effect_size_r": round(float(r_effect), 4),
            "reject_H0": bool(p_wilcoxon < 0.05),
        }

    return summary


def save_comparison_boxplot(df_metrics: pd.DataFrame, output_png: Path) -> None:
    """Genera gráfico comparativo GC vs GE (Figura 3 del informe)."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), sharey=True)
    specs = [
        ("f1_seg", "F1 Segmentación"),
        ("f1_attr", "F1 Atributos"),
        ("fitness", "Fitness (IMf 0.20)"),
        ("precision", "Precision (ETConf.)"),
    ]
    for ax, (col, title) in zip(axes, specs):
        ax.boxplot(
            [df_metrics[f"{col}_gc"], df_metrics[f"{col}_ge"]],
            tick_labels=["Control (GC)", "Pipeline (GE)"],
            patch_artist=True,
        )
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Comparación de Indicadores: Grupo de Control vs. Grupo Experimental")
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def write_evaluation_outputs(df_metrics: pd.DataFrame, results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(results_dir / "ficha_metricas_S1_S25.csv", index=False, encoding="utf-8")
    stats_summary = compute_descriptive_and_wilcoxon(df_metrics)
    (results_dir / "estadisticos_wilcoxon.json").write_text(
        json.dumps(stats_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_comparison_boxplot(df_metrics, results_dir / "figures" / "fig3_comparacion_indicadores.png")
    return stats_summary
