# Causal Speech Prediction with Neural Audio Codecs

[Project report](paper/main.pdf) · [Findings and checkpoint guide](docs/ARCHIVE.md) · [Six trained models](https://github.com/whatanicedaytorunaway/causal-speech-prediction/releases/tag/v1.0.0)

An independent PyTorch reimplementation of selected frame-wise prediction methods from [Wang, Yang & Wang (2026)](https://doi.org/10.1016/j.csl.2025.101892), with two extensions developed for this project.

**Can speech quality improve even when the predicted tokens stay the same?** On 651 WSJCAM0 test utterances, revising one frame of FACodec decoder context improved three objective scores for each of eight speakers. A separate experiment explored forecasting the waveform directly from complex spectra.

[Run the analysis](#check-the-numbers-on-a-cpu) · [Training guide](REPRODUCING.md) · [Sources and acknowledgments](docs/SOURCES.md)

## What comes from the paper?

The reference is *A speech prediction model based on codec modeling and transformer decoding*, Computer Speech & Language 96, 101892. This project focuses on frame-wise prediction in Section 5.2. The packet loss concealment benchmark falls outside its scope.

| Origin | Method | Implementation |
| --- | --- | --- |
| Wang et al., Table 3 | Token2Token ablation. A causal Transformer predicts the next discrete codec indices. | [Classifier](speechpred/model.py) and [strict one-hop model](autodl_fac/core.py) (`token`) |
| Wang et al., main method | Emb+Token2Emb. Predict continuous acoustic embeddings from tokens and embeddings, using MAE before and after quantization (`L_pre + 0.2 L_post`). | [Embedding baseline](autodl_fac/core.py) (`emb`) |
| Third-party components | Frozen Meta EnCodec and Amphion FACodec V1, plus pretrained DNSMOS models | [Versions, credits and licenses](docs/SOURCES.md) |
| Project extensions | Estimate a revised boundary frame, isolate its effect with fixed forecast tokens, and explore direct spectral prediction | [Boundary correction](autodl_fac/core.py) and [spectral inference](waveform/inference.py) |

### Reimplementation scope and local baselines

Each FACodec prediction uses one second of observed audio to predict the next 12.5 ms. This implementation uses a smaller four-layer, 256-wide Transformer, strict history windows and a 32-epoch training cap. The paper's main system used 12 layers, width 512, four-second training crops and a 200-epoch budget. Exact recording identity and scoring equivalence remain unverified. All scores below come from local runs.

| FACodec predictor | STOI | PESQ-WB | DNSMOS OVR |
| --- | ---: | ---: | ---: |
| Token2Token | 0.7191 | 1.2873 | 2.0530 |
| Emb+Token2Emb | 0.7582 | 1.3635 | 2.3064 |
| Emb+Token2Emb with boundary correction | **0.7652** | **1.3893** | **2.4354** |

The corrected system gained **0.0070 STOI, 0.0258 PESQ-WB and 0.1290 DNSMOS OVR** over the separately trained embedding baseline. The experiment below isolates the decoder change within one checkpoint. [Means](evidence/means.csv) · [Paired contrasts](evidence/contrasts.csv)

## Extension 1 · FACodec boundary correction

At one midpoint in each of 200 validation utterances, we encoded the same history twice, with and without the true next 12.5 ms. Only **88 of 1,200** codebook indices at the boundary stayed the same. Every six-code tuple changed. This [diagnostic](autodl_fac/context.py) uses future audio. During prediction, the model sees only past audio.

A second prediction head learns to estimate the revised last frame from the observed second. It replaces the last of 16 context frames supplied to the decoder.

We decoded two versions of the same forecast, holding the checkpoint, next-frame tokens, timbre and scale fixed. In one condition the decoder kept the original final context frame. In the other it used the model's revised estimate. Previously emitted audio stayed untouched.

![Gains from correcting the final context frame at fixed forecast tokens. Each of the eight speakers improved on all three measures.](docs/boundary.png)

| Metric | Correction off | Correction on | Paired gain | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| STOI | 0.7579 | 0.7652 | **+0.0073** | 0.0055 to 0.0092 |
| PESQ-WB | 1.3613 | 1.3893 | **+0.0280** | 0.0187 to 0.0371 |
| DNSMOS OVR | 2.3055 | 2.4354 | **+0.1299** | 0.0938 to 0.1655 |

These are utterance-weighted means over 651 WSJCAM0 test utterances, covering 374,876 one-hop predictions. The [paired analysis](evidence/contrasts.csv) compares `repair` with `aux_only`. It resamples whole speakers 4,000 times.

## Extension 2 · Direct spectral prediction

This alternative predicts 200 waveform samples from past spectra. A residual network adjusts phase extrapolations, then an inverse FFT and a history-based gain filter produce the forecast.

A 1.79M-parameter predictor scored 0.8532 STOI, 2.5852 PESQ-WB and 2.8894 DNSMOS OVR. Its harmonic baseline with observed-error feedback scored 0.7908, 2.0183 and 2.5482. Training differed across these systems, so the comparison measures their total difference. [Protocol and controls](DIRECT_SPECTRAL_SUPPLEMENT.md)

## Additional experiment · Matched 200 ms forecasts

Across 23,147 matched blocks, the EnCodec language model scored higher on STOI (0.2370 vs. 0.2158) while FACodec scored higher on DNSMOS OVR (2.7900 vs. 1.9424). Both increased STOI over last-frame repetition. Both also reduced PESQ-WB. [Per-utterance scores](evidence/block_scores.csv)

This longer forecast tests autoregressive rollout from one second of history. Its scores cannot be compared directly with the 12.5 ms results above.

## Limitations

The test set covers eight speakers. The intervals quantify speaker sampling uncertainty for fixed trained models. Training variability and human listening judgments remain open questions. Differences in data and evaluation also prevent a controlled ranking against the published system.

## Check the numbers on a CPU

Use Python 3.12 from the repository root. The analysis reads archived scores and requires no recordings, model weights or GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 matplotlib==3.10.7
python analyze.py
python waveform/analyze_wave.py
python scripts/plot_boundary.py
```

The first script checks the codec results and prints `All checks passed`. The second checks spectral model selection and prints paired differences. The last redraws the chart above. Full training and rescoring from audio require the specific course archive and additional dependencies. See the [reproduction guide](REPRODUCING.md).

## Code and data

- [speechpred](speechpred) contains the codec language models and rolling evaluation.
- [autodl_fac](autodl_fac) contains the one-hop training pipeline, model selection and ablations.
- [waveform](waveform) contains the spectral recipe, inference and evaluation. [Training code](waveform/training) is grouped by model, loss and training stage. The [recipe](waveform/recipe.json) records the order and settings.
- [tests](tests) checks causality, frame alignment, data integrity and model selection. Run `python -m unittest discover -s tests -v` in the full environment.

This course research project includes per-utterance measurements and corpus identifiers. The [model release](https://github.com/whatanicedaytorunaway/causal-speech-prediction/releases/tag/v1.0.0) holds six trained predictors. Recordings and third-party pretrained weights are excluded. The included Amphion code retains its [upstream license](artifacts/sources/amphion/LICENSE). See [sources and acknowledgments](docs/SOURCES.md) for the dataset, prior work, third-party components and use of OpenAI Codex.
