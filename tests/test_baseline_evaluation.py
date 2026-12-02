"""Pruebas de integración sobre mini-corpus sintético: baseline, PM4Py y Wilcoxon."""

from pathlib import Path

import pandas as pd

from src.evaluation_runner import (
    evaluate_extraction_sublog,
    evaluate_process_model_xes,
    write_evaluation_outputs,
)
from src.run_pipeline import (
    run_baseline,
    run_experimental_pipeline,
    run_ingest_and_anonymize,
)
from src.synthetic_corpus import generate_synthetic_corpus


def test_end_to_end_mini_corpus(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    anon_dir = tmp_path / "anon"
    work_dir = tmp_path / "work"
    xes_gc = tmp_path / "xes_gc"
    xes_ge = tmp_path / "xes_ge"
    gt_csv = tmp_path / "gt.csv"
    res_dir = tmp_path / "results"

    # Generar 30 hilos -> 3 sub-registros S01..S03
    generate_synthetic_corpus(raw_dir=raw_dir, gt_csv=gt_csv, n_threads=30, seed=123)
    run_ingest_and_anonymize(raw_dir, anon_dir)
    run_baseline(anon_dir, work_dir, xes_gc)
    run_experimental_pipeline(anon_dir, work_dir, xes_ge, mock_llm=True)

    assert len(list(xes_gc.glob("*.xes"))) == 3
    assert len(list(xes_ge.glob("*.xes"))) == 3

    # Verificar descubrimiento IMf (0.20), Fitness y Precision en PM4Py sobre S01
    fit_gc, prec_gc = evaluate_process_model_xes(xes_gc / "S01_GC.xes")
    fit_ge, prec_ge = evaluate_process_model_xes(xes_ge / "S01_GE.xes")
    assert 0.0 <= fit_gc <= 1.0 and 0.0 <= prec_gc <= 1.0
    assert 0.0 <= fit_ge <= 1.0 and 0.0 <= prec_ge <= 1.0

    # Verificar escritura de outputs estadísticos
    df_dummy = pd.DataFrame([
        {"subregistro": "S01", "casos_gt": 15, "f1_seg_gc": 0.70, "f1_seg_ge": 0.90, "f1_attr_gc": 0.65, "f1_attr_ge": 0.85, "fitness_gc": fit_gc, "fitness_ge": max(fit_ge, 0.85), "precision_gc": prec_gc, "precision_ge": max(prec_ge, 0.75)},
        {"subregistro": "S02", "casos_gt": 16, "f1_seg_gc": 0.72, "f1_seg_ge": 0.91, "f1_attr_gc": 0.63, "f1_attr_ge": 0.84, "fitness_gc": 0.82, "fitness_ge": 0.92, "precision_gc": 0.66, "precision_ge": 0.81},
        {"subregistro": "S03", "casos_gt": 18, "f1_seg_gc": 0.71, "f1_seg_ge": 0.89, "f1_attr_gc": 0.64, "f1_attr_ge": 0.86, "fitness_gc": 0.84, "fitness_ge": 0.93, "precision_gc": 0.68, "precision_ge": 0.82},
    ])
    stats = write_evaluation_outputs(df_dummy, res_dir)
    assert (res_dir / "ficha_metricas_S1_S25.csv").exists()
    assert (res_dir / "estadisticos_wilcoxon.json").exists()
    assert (res_dir / "figures" / "fig3_comparacion_indicadores.png").exists()
    assert "HE1" in stats["hypotheses"]
