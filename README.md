# Pipeline Algorítmico NLP + LLM y Minería de Procesos para MYPES (Brandimp)

Implementación del proyecto de investigación:
> *Desarrollo de un pipeline algorítmico basado en procesamiento de lenguaje natural y modelos de lenguaje para mejorar la calidad de extracción de la información y la calidad conductual del modelo de procesos de venta en micro y pequeñas empresas* (USIL, Lima - Perú, 2026).

## Estructura del Repositorio

```text
├── src/
│   ├── ingestion_parser.py      # Sprint 1: parseo de exportaciones .txt (UTF-8)
│   ├── local_anonymizer.py      # Sprint 1: disociación local (regex + spaCy + SHA-256)
│   ├── schemas.py               # Esquemas Pydantic (Anexo A6.2)
│   ├── case_segmenter.py        # Sprint 2: segmentación semántica (Case ID) con Gemini 2.5 Flash
│   ├── event_extractor.py       # Sprint 3: extracción Activity/Timestamp/Resource
│   ├── xes_exporter.py          # Sprint 4: serialización IEEE 1849-2016 + validación XSD
│   ├── heuristic_baseline.py    # Sprint 4: grupo de control (corte 24 h + reglas léxicas)
│   ├── evaluation_runner.py     # Sprint 4: Kappa, F1, IMf 0.20, Fitness, Precision, Wilcoxon
│   ├── synthetic_corpus.py      # Generador de corpus conversacional de prueba (250 hilos)
│   └── run_pipeline.py          # Orquestador CLI
├── prompts/                     # PROMPT_SEGMENTACION.txt, PROMPT_EXTRACCION.txt
├── resources/                   # xes-ieee-1849-2016.xsd
├── data/                        # raw_private/ (no publicado por Ley N° 29733), ground_truth/
├── results/                     # ficha_metricas_S1_S25.csv, estadísticos y figuras
├── tests/                       # Suite de pruebas automatizadas (pytest)
└── requirements.txt             # Python 3.11.9, pydantic 2.9.2, pm4py 2.7.11, etc.
```

## Instalación (Python 3.11.9)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download es_core_news_md
```

Configurar variables de entorno copiando `.env.example` a `.env` y asignando `GEMINI_API_KEY`.

## Ejecución Rápida

1. **Generar corpus sintético de prueba (250 hilos + Ground Truth)** (cuando no se tienen aún exportaciones reales de WhatsApp):
   ```powershell
   .\.venv\Scripts\python.exe -m src.synthetic_corpus --threads 250
   ```
2. **Ejecutar pipeline completo con Gemini 2.5 Flash** (requiere `GEMINI_API_KEY`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.run_pipeline --step all
   ```
   *(Para pruebas offline sin API key, añadir `--mock-llm`).*
3. **Ejecutar pruebas unitarias y de integración:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/ -v
   ```

## Protección de Datos (Ley N° 29733)

Por cumplimiento de la **Ley N° 29733** (Ley de Protección de Datos Personales del Perú), el repositorio no incluye historiales conversacionales reales ni archivos `.txt` de clientes. Únicamente se publican el código fuente, los prompts, los esquemas y los resultados agregados.
