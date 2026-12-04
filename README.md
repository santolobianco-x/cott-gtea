# cott-gtea

Replica di **CoTT** (EMNLP 2026, `2026.emnlp-main.1163`) sul dataset **GTEA**, per il corso di
Fondamenti di Analisi Dati.

CoTT etichetta automaticamente le **azioni atomiche** di un video egocentrico (inizio, fine e
descrizione di ogni azione) con un modello visione-linguaggio, in tre passi:

1. **Stage 1 - Transition captioning**: descrive cosa cambia tra un frame e il successivo;
2. **Stage 2 - Action grouping**: raggruppa le transizioni in azioni (solo testo);
3. **Stage 3 - Refinement**: rifinisce inizio e fine di ogni azione guardando di nuovo i frame.

Le etichette prodotte servono poi ad addestrare **CoTT-Lite**, un modello leggero che riconosce
le azioni *online*, cioè mentre il video scorre.

## Differenze rispetto al paper

| | Paper | Qui |
|---|---|---|
| Modello | modelli grandi (anche via API) | **Qwen2.5-VL-3B-Instruct** (Q4_K_M) in locale, su un Mac M1 Pro da 8 GB |
| Feature di CoTT-Lite | EgoVideo | **CLIP ViT-B/16** (più leggero) |
| Deduplicazione dello Stage 3 | assente | **aggiunta nostra**: unisce le azioni quasi uguali (tIoU ≥ 0.5) |
| Confidenza | assente | lo Stage 3 chiede anche una confidenza (risultata **non informativa**) |

## Risultati

F1 (pooled) su tutti i 28 video di GTEA, a tre soglie di tIoU (tag `final` in `results/`):

| Metodo | F1@0.3 | F1@0.5 | F1@0.7 |
|---|---|---|---|
| Stage 2 | 48.7 | 22.1 | 7.1 |
| **Stage 3 (CoTT)** | 45.3 | **28.2** | 10.8 |
| Stage 3 + Dedup | 49.8 | **30.5** | 10.7 |
| Baseline sliding-window | 30.7 | 13.6 | 3.2 |
| Baseline whole-video | 32.0 | 15.7 | 3.8 |
| Controllo cieco: griglia fissa (2 s ogni 3 s) | 51.6 | 27.3 | 7.8 |
| CoTT-Lite (label: Stage 3) | 38.9 | 23.7 | 7.6 |
| CoTT-Lite (label: Stage 3 + Dedup) | 43.6 | 24.3 | 8.3 |
| CoTT-Lite (label: GT, limite superiore) | 67.4 | 48.6 | 24.9 |
| CoTT-Lite (label: griglia, livello del caso) | 51.9 | 22.7 | 6.0 |

In sintesi:
- lo Stage 3 batte nettamente le due baseline con lo stesso modello (+12.6 e +14.6 punti a tIoU 0.5);
- però, a tIoU 0.5, **non è distinguibile da una griglia fissa** che non guarda il video
  (differenza +0.9, IC 95% [-3.6, +5.6]): con un modello da 3B la localizzazione è il punto debole;
- la deduplicazione aggiunge circa 2 punti.

Il confronto statistico completo (bootstrap e Wilcoxon con correzione di Holm) è in
`results/compare_final_*.csv`.

## Struttura

```
cott-gtea/
├── main.py              # CoTT-Labeler: pipeline, baseline, valutazione, analisi, confronto
├── main_lite.py         # CoTT-Lite: feature CLIP e training
├── environment.yml      # ambiente conda
├── data/                # dataset GTEA (da scaricare, vedi data/README.md)
├── src/
│   ├── config.py        # TUTTI i parametri: server, modello, stage, valutazione, CoTT-Lite
│   ├── model_client.py  # chiamate al server del modello
│   ├── baselines.py     # baseline sliding-window, whole-video e griglia cieca
│   ├── labeler/         # frame, Stage 1-3, deduplicazione, file .srt
│   ├── evaluation/      # metrica (F1 con matching ungherese), analisi errori, confronto statistico
│   ├── lite/            # CoTT-Lite: dataset, feature, modello, training, streaming
│   └── utils/           # funzioni comuni (immagini, file JSON, parsing delle risposte)
├── outputs/             # output per video: stage1/, stage2/, stage3/, baseline_*/, lite_*/, .srt
└── results/             # summary.csv, risultati per video, analisi e confronti
```

## Installazione

1. Crea l'ambiente:
   ```bash
   conda env create -f environment.yml
   conda activate cott_gtea
   ```
2. Scarica i video e le label di GTEA in `data/` (istruzioni in `data/README.md`).
3. Avvia un server compatibile con le API OpenAI (per esempio llama.cpp) con
   **Qwen2.5-VL-3B-Instruct** sulla porta **9931**.
   Indirizzo e nome del modello si cambiano in `src/config.py` (`API_URL`, `MODEL_NAME`).

Il server serve solo per la pipeline e per le baseline slide e whole. Valutazione, analisi,
confronti, griglia cieca e CoTT-Lite funzionano anche senza.

## Uso

### CoTT-Labeler

```bash
# pipeline completa (frame -> Stage 1 -> Stage 2 -> Stage 3 -> dedup -> .srt -> valutazione)
python main.py --video_id S1_Coffee_C1
python main.py --all

# ripartire da uno stage, riusando gli output precedenti
python main.py --all --from-stage 3

# rifare tutto da zero, ignorando i checkpoint
python main.py --video_id S1_Coffee_C1 --force
```

La pipeline riprende da dove si era fermata: se si interrompe, basta rilanciare lo stesso comando.

### Baseline

```bash
python main.py --all --baseline slide    # sliding-window (serve il server)
python main.py --all --baseline whole    # whole-video (serve il server)
python main.py --all --baseline grid     # griglia cieca, senza modello
```

### Valutazione, analisi e confronto (senza modello)

```bash
python main.py --all --eval-only --tag final   # F1 a tIoU 0.3/0.5/0.7 di tutti i metodi
python main.py --all --analyze  --tag final    # analisi degli errori
python main.py --all --compare  --tag final    # confronto statistico (riferimento: Stage 3)
```

`--tag` dà un nome all'esperimento nei file di `results/`.
La deduplicazione viene ricalcolata ogni volta. Le sue opzioni sono `--dedup-strategy`
(`keep`, `mean`, `union`), `--dedup-thr` e `--min-conf`.

### CoTT-Lite

```bash
python main_lite.py features                    # feature CLIP di tutti i video
python main_lite.py train --labels stage3       # pseudo-label di CoTT
python main_lite.py train --labels stage3_dedup # pseudo-label di CoTT + dedup
python main_lite.py train --labels gt           # label vere: limite superiore
python main_lite.py train --labels grid         # griglia cieca: livello del caso
```

`train` fa la cross-validation per soggetto (4 fold: si addestra su 3 soggetti e si testa sul quarto),
l'inferenza in streaming e la valutazione. Di default usa la CPU, la più affidabile per le GRU;
con `--device mps` usa la GPU del Mac.

## Rigenerare i risultati di `results/`

Gli output in `outputs/` sono già nel repository, quindi i risultati si rigenerano in pochi
secondi, senza modello. L'ordine conta: le due varianti della dedup vanno lanciate **prima** di
`final`, perché `--eval-only` riscrive gli output della dedup.

```bash
python main.py --all --eval-only --dedup-strategy mean  --tag dedup_mean
python main.py --all --eval-only --dedup-strategy union --tag dedup_union
python main.py --all --eval-only --tag final
python main.py --all --analyze   --tag final
python main.py --all --compare   --tag final
```