"""Orquestador CLI del pipeline completo (Sprints 1-4) por lotes S01..S25."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.case_segmenter import segment_thread
from src.evaluation_runner import (
    evaluate_extraction_sublog,
    evaluate_process_model_xes,
    save_petri_net_figure,
    write_evaluation_outputs,
)
from src.event_extractor import extract_case_events
from src.heuristic_baseline import run_heuristic_baseline_on_thread
from src.ingestion_parser import load_threads_from_dir, partition_sublogs, save_sublogs_json
from src.local_anonymizer import anonymize_sublogs
from src.schemas import CaseSegment, EventRecord, ThreadSegmentationOutput
from src.xes_exporter import export_events_to_xes

load_dotenv()


def _load_sublogs(anon_dir: Path) -> dict[str, list[dict]]:
    sublogs: dict[str, list[dict]] = {}
    for p in sorted(anon_dir.glob("S*.json")):
        payload = json.loads(p.read_text(encoding="utf-8"))
        sublogs[payload["sublog_id"]] = payload["threads"]
    if not sublogs:
        raise FileNotFoundError(f"No se encontraron sub-registros S*.json en {anon_dir}")
    return sublogs


def run_ingest_and_anonymize(raw_dir: Path, anon_dir: Path) -> None:
    aliases_env = os.getenv("OPERATOR_ALIASES", "")
    aliases = [a.strip() for a in aliases_env.split(",") if a.strip()] or None
    threads = load_threads_from_dir(raw_dir, operator_aliases=aliases)
    if not threads:
        raise FileNotFoundError(f"No hay archivos .txt en {raw_dir}")
    sublogs = partition_sublogs(threads, threads_per_sublog=10)
    clean_sublogs = anonymize_sublogs(sublogs)
    written = save_sublogs_json(clean_sublogs, anon_dir)
    print(f"[Sprint 1] Procesados {len(threads)} hilos en {len(written)} sub-registros anonimizados -> {anon_dir}")


def run_experimental_pipeline(
    anon_dir: Path,
    work_dir: Path,
    xes_ge_dir: Path,
    mock_llm: bool = False,
) -> None:
    sublogs = _load_sublogs(anon_dir)
    seg_dir = work_dir / "segments"
    ext_dir = work_dir / "events"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for sub_id, threads in sublogs.items():
        seg_cache = seg_dir / f"{sub_id}_segments.json"
        if seg_cache.exists():
            seg_data = json.loads(seg_cache.read_text(encoding="utf-8"))
            segs = {tid: ThreadSegmentationOutput.model_validate(val) for tid, val in seg_data.items()}
        else:
            segs = {}
            for t in threads:
                segs[t["thread_id"]] = segment_thread(t, mock_llm=mock_llm)
            seg_cache.write_text(
                json.dumps({k: v.model_dump(mode="json") for k, v in segs.items()}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        ext_cache = ext_dir / f"{sub_id}_events.json"
        sublog_events: list[EventRecord] = []
        if ext_cache.exists():
            ev_data = json.loads(ext_cache.read_text(encoding="utf-8"))
            for ev_list in ev_data.values():
                sublog_events.extend(EventRecord.model_validate(e) for e in ev_list)
        else:
            ev_by_thread: dict[str, list[dict]] = {}
            for t in threads:
                tid = t["thread_id"]
                t_events: list[EventRecord] = []
                for seg in segs[tid].segments:
                    res = extract_case_events(seg, t["messages"], mock_llm=mock_llm)
                    t_events.extend(res.events)
                ev_by_thread[tid] = [e.model_dump(mode="json") for e in t_events]
                sublog_events.extend(t_events)
            ext_cache.write_text(json.dumps(ev_by_thread, ensure_ascii=False, indent=2), encoding="utf-8")

        out_xes = xes_ge_dir / f"{sub_id}_GE.xes"
        export_events_to_xes(sublog_events, out_xes)
        print(f"[GE {sub_id}] XES validado IEEE 1849 -> {out_xes.name}")

    elapsed = time.time() - t0
    print(f"[Sprints 2-4 GE] Completado en {elapsed:.1f}s (mock_llm={mock_llm})")


def run_baseline(anon_dir: Path, work_dir: Path, xes_gc_dir: Path) -> None:
    sublogs = _load_sublogs(anon_dir)
    gc_dir = work_dir / "baseline"
    gc_dir.mkdir(parents=True, exist_ok=True)

    for sub_id, threads in sublogs.items():
        segs: dict[str, dict] = {}
        ev_by_thread: dict[str, list[dict]] = {}
        sublog_events: list[EventRecord] = []

        for t in threads:
            tid = t["thread_id"]
            seg, evs = run_heuristic_baseline_on_thread(t)
            segs[tid] = seg.model_dump(mode="json")
            ev_by_thread[tid] = [e.model_dump(mode="json") for e in evs]
            sublog_events.extend(evs)

        (gc_dir / f"{sub_id}_segments.json").write_text(json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
        (gc_dir / f"{sub_id}_events.json").write_text(
            json.dumps(ev_by_thread, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        out_xes = xes_gc_dir / f"{sub_id}_GC.xes"
        export_events_to_xes(sublog_events, out_xes)
        print(f"[GC {sub_id}] Baseline XES validado -> {out_xes.name}")


def run_evaluation(
    anon_dir: Path,
    work_dir: Path,
    xes_gc_dir: Path,
    xes_ge_dir: Path,
    gt_csv: Path,
    results_dir: Path,
) -> None:
    sublogs = _load_sublogs(anon_dir)
    gt_all = pd.read_csv(gt_csv)
    rows: list[dict] = []

    for sub_id, threads in sublogs.items():
        thread_ids = [t["thread_id"] for t in threads]
        gt_sub = gt_all[gt_all["hilo_id"].isin(thread_ids)]

        # Cargar predicciones GC y GE
        gc_segs = {
            k: ThreadSegmentationOutput.model_validate(v)
            for k, v in json.loads((work_dir / "baseline" / f"{sub_id}_segments.json").read_text(encoding="utf-8")).items()
        }
        gc_evs = {
            k: [EventRecord.model_validate(e) for e in v]
            for k, v in json.loads((work_dir / "baseline" / f"{sub_id}_events.json").read_text(encoding="utf-8")).items()
        }
        ge_segs = {
            k: ThreadSegmentationOutput.model_validate(v)
            for k, v in json.loads((work_dir / "segments" / f"{sub_id}_segments.json").read_text(encoding="utf-8")).items()
        }
        ge_evs = {
            k: [EventRecord.model_validate(e) for e in v]
            for k, v in json.loads((work_dir / "events" / f"{sub_id}_events.json").read_text(encoding="utf-8")).items()
        }

        f1_seg_gc, f1_attr_gc, casos_gt = evaluate_extraction_sublog(threads, gt_sub, gc_segs, gc_evs)
        f1_seg_ge, f1_attr_ge, _ = evaluate_extraction_sublog(threads, gt_sub, ge_segs, ge_evs)

        fit_gc, prec_gc = evaluate_process_model_xes(xes_gc_dir / f"{sub_id}_GC.xes")
        fit_ge, prec_ge = evaluate_process_model_xes(xes_ge_dir / f"{sub_id}_GE.xes")

        rows.append(
            {
                "subregistro": sub_id,
                "casos_gt": casos_gt,
                "f1_seg_gc": round(f1_seg_gc, 4),
                "f1_seg_ge": round(f1_seg_ge, 4),
                "f1_attr_gc": round(f1_attr_gc, 4),
                "f1_attr_ge": round(f1_attr_ge, 4),
                "fitness_gc": round(fit_gc, 4),
                "fitness_ge": round(fit_ge, 4),
                "precision_gc": round(prec_gc, 4),
                "precision_ge": round(prec_ge, 4),
            }
        )
        print(
            f"[{sub_id}] F1_seg: {f1_seg_gc:.3f}->{f1_seg_ge:.3f} | "
            f"F1_attr: {f1_attr_gc:.3f}->{f1_attr_ge:.3f} | "
            f"Fit: {fit_gc:.3f}->{fit_ge:.3f} | Prec: {prec_gc:.3f}->{prec_ge:.3f}"
        )

    df_metrics = pd.DataFrame(rows)
    stats = write_evaluation_outputs(df_metrics, results_dir)

    # Intentar generar redes de Petri de un sub-registro representativo (S04 si existe, sino el primero)
    rep = "S04" if (xes_ge_dir / "S04_GE.xes").exists() else sorted(sublogs.keys())[0]
    save_petri_net_figure(xes_gc_dir / f"{rep}_GC.xes", results_dir / "figures" / f"fig2_{rep}_petri_gc.png")
    save_petri_net_figure(xes_ge_dir / f"{rep}_GE.xes", results_dir / "figures" / f"fig2_{rep}_petri_ge.png")

    print("\n=== RESUMEN ESTADÍSTICO (WILCOXON PAREADO) ===")
    for hyp, info in stats["hypotheses"].items():
        print(
            f"{hyp} ({info['label']}): Mediana GC={info['gc']['median']:.3f} vs GE={info['ge']['median']:.3f} | "
            f"W={info['wilcoxon_W']}, p={info['wilcoxon_p']:.2e}, r={info['effect_size_r']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline NLP+LLM y Minería de Procesos - Brandimp")
    parser.add_argument(
        "--step",
        choices=["ingest", "pipeline", "baseline", "evaluate", "all"],
        default="all",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_private"))
    parser.add_argument("--anon-dir", type=Path, default=Path("data/anonymized"))
    parser.add_argument("--work-dir", type=Path, default=Path("data/intermediate"))
    parser.add_argument("--xes-gc-dir", type=Path, default=Path("data/xes/gc"))
    parser.add_argument("--xes-ge-dir", type=Path, default=Path("data/xes/ge"))
    parser.add_argument("--gt-csv", type=Path, default=Path("data/ground_truth/ground_truth.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--mock-llm", action="store_true", help="Ejecuta modo simulado offline sin GEMINI_API_KEY")
    args = parser.parse_args()

    if args.step in ("ingest", "all"):
        run_ingest_and_anonymize(args.raw_dir, args.anon_dir)
    if args.step in ("baseline", "all"):
        run_baseline(args.anon_dir, args.work_dir, args.xes_gc_dir)
    if args.step in ("pipeline", "all"):
        run_experimental_pipeline(args.anon_dir, args.work_dir, args.xes_ge_dir, mock_llm=args.mock_llm)
    if args.step in ("evaluate", "all"):
        run_evaluation(args.anon_dir, args.work_dir, args.xes_gc_dir, args.xes_ge_dir, args.gt_csv, args.results_dir)


if __name__ == "__main__":
    main()
