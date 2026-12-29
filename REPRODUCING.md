# Reproducing the experiments

All commands run from the directory containing this file. The results supplied here are numerical records. For the main findings, see the [project overview](README.md). The Git tree excludes recordings, weights and feature caches. Selected project checkpoints are in the [private release](docs/ARCHIVE.md). See [sources and licenses](docs/SOURCES.md). OpenAI Codex assisted with implementation, experimental execution, analysis, figures and writing.

## Check the archived results without training

Use Python 3.12 in a new directory. This path requires neither the course archive nor a GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 matplotlib==3.10.7
python analyze.py
python waveform/analyze_wave.py
```

The analysis reads only the packaged evidence, prints the selected epochs, means, paired contrasts, context agreement and block scores, checks them against the archived summaries, and writes a supplementary speaker plot as speakers.pdf in the working directory. It checks 200 validation and 651 test utterances, all nine one-hop conditions and both codecs on the same 23,147 blocks. Run without Python optimization so assertions remain enabled. Recreating metric values from audio requires the full workflow below.

| Experiment | Numerical records | Implementation |
|---|---|---|
| 200 ms forecasts and paired contrasts | `evidence/block_scores.csv`, `block_protocol.json`, `block_effects.json`, `forecast_token_agreement.csv` | `speechpred/model.py`, `cache.py`, `train.py`, `evaluate.py` |
| Initial model training and validation continuation | `evidence/training_losses.csv`, `validation_continuation.json` | `configs/formal.toml`, `speechpred/train.py` |
| Native-frame EnCodec comparison | `evidence/encodec_native_scores.csv`, `encodec_native_protocol.json` | `speechpred/evaluate.py` |
| FACodec code stability and model selection | `evidence/context.csv`, `token.json`, `emb.json`, `repair.json` | `autodl_fac/context.py`, `fit.py`, `pipeline.py` |
| One-hop FACodec test, ablation and oracles | `evidence/paired_scores.csv`, `means.csv`, `contrasts.csv` | `autodl_fac/core.py`, `score.py` |
| Direct spectral forecasts | `waveform/evidence/` | [Spectral forecast supplement](DIRECT_SPECTRAL_SUPPLEMENT.md) |

Each row of paired_scores.csv identifies a split, utterance, speaker, number of predicted hops and system. The columns stoi, pesq and dnsmos are standard STOI, wideband PESQ and the non-personalized P.835 overall score. Utterances have equal weight. The one-hop bootstrap resamples speakers 4,000 times (NumPy seed 1443) and includes all corresponding utterances with multiplicity. The 200 ms bootstrap also uses 4,000 speaker resamples, with seed 4242. After installing the full environment, reproduce the latter from the paired CSV with `python -m scripts.summarize_scores`. Intervals exclude variability across training runs.

## Full environment and assets

Use a fresh Linux x86-64 checkout with Python 3.12, Bash, curl, a C/C++ build toolchain, libsndfile, a CUDA 12.8 compatible NVIDIA driver and BF16 support. Reserve at least 160 GiB free on SSD for the full run, including about 130 GiB of reusable FACodec features. The one-hop experiments ran on an RTX 4080 SUPER. The initial discrete study used FP32 on Apple M4 with PyTorch 2.8.0. Its original package list is requirements.lock.txt. The following unified Linux setup adds EnCodec and Matplotlib to the one-hop environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==80.9.0 wheel numpy==1.26.4 Cython==3.0.12
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r linux.lock encodec==0.1.1 matplotlib==3.10.7
python -m pip check
python -m unittest discover -s tests -v
bash scripts/fetch_assets.sh
mkdir -p data/raw
```

Full training requires authorized access to the exact WSJCAM0 WAV archive used in the course. Other distributions may have different filenames, splits or encodings. Place it at data/raw/final_proj_wsj0.zip. Its SHA-256 is 4667f75441fb4e942d7586a6b1a9f8080af884ed9595de94a6f6381d46106807. Do not extract or repack it. The downloader fetches the pretrained codec and metric assets and checks their digests. The Amphion source subset is included under its upstream license.

## Reproduction from audio

These commands include full training. Use an empty run directory and leave the configuration fixed. The block study is separate from the strict one-hop study.

```bash
export SPEECHPRED_DEVICE=cuda
bash scripts/reproduce.sh prepare
bash scripts/reproduce.sh train
python -m autodl_fac.pipeline develop
python -m autodl_fac.pipeline freeze
python -m autodl_fac.pipeline test
bash scripts/reproduce.sh block
python -m autodl_fac.context
```

1. Preparation verifies the archive against the generated manifest, checks split integrity and builds whole-utterance token caches. The two discrete LMs use configs/formal.toml. Their validation-selected checkpoints are runs/formal/{encodec,facodec}/best.pt. The FACodec checkpoint supplies the initial LM control named legacy. For a separate Apple run use SPEECHPRED_DEVICE=mps for the block commands and move the archive, manifest and FACodec best.pt to Linux before development.
2. Development uses the waveform archive directly. Each strict example has exactly 16,000 observed samples. Only training targets and privileged diagnostics see the following 200. The history, scale and timbre seen by the predictor have no right context. The 1,630,678 training positions and 9,648 validation positions are cached in fac_results/cache. All three predictors share positions and shuffling. Training uses a 32-epoch cap with validation patience 9. Checkpoints store optimizer, scheduler, current model and selected weights. Running develop again before freeze resumes intact shards and completed epochs.
3. The original run interleaved models at epoch boundaries and stopped after 32 epochs each. The archived logs retain done=false because the original longer schedule was paused. The portable driver runs arms sequentially and marks completion at 32. Both use the weights field selected by validation improvement greater than 0.0001. Expected epochs were 28, 32 and 29. The original scoring workers ran concurrently. This package scores sequentially with the same prediction and metric functions. GPU kernels and device changes can affect scores and selected epochs. The supplied hashes in evidence/frozen.json describe the original run, including its worker scripts, and are provenance records rather than expected hashes for new runs.
4. Validation uses up to 20 eligible utterances per speaker, ordered by decoded PCM hash. Repair advances if STOI increases and neither quality measure falls relative to emb. Freezing records the decision, identities and hashes in fac_results/frozen.json, blocks further development and gates test access. A fresh run that fails the gate omits repair and aux_only from its test. Do not use test scores for selection. Use a new independent directory for changed inputs or configurations.
5. Results are in fac_results/{validation,test}.json and matching per-utterance directories. The key delta_low_high contains each gain and its percentile limits. The 200 ms study writes runs/formal/{encodec,facodec}/block/utterances.jsonl and reports in runs/formal/analysis. The final context command uses CPU inference on the validation panel only and exclusively creates context.csv. It selects the middle eligible origin of each utterance and compares the six indices before and after appending one true hop. It is a diagnostic independent of the gate.
6. For the intervention, forecast in core.py uses the same repair weights, next-frame IDs and timbre for repair and aux_only. Only the last warm-up tuple changes. The local_oracle sees the true next tuple, repair_oracle also sees the revised neighbor and full_oracle reconstructs the complete recording. These are diagnostics only. The 200 ms block oracles belong to a different protocol.

The numerical evidence remains under evidence throughout. No scripts write into that directory.

### Native-frame EnCodec reference comparison

After preparing the archive and training the discrete baseline, run the following command to score the EnCodec LM one native hop at a time on the test split. Each origin advances by one 320-sample hop on EnCodec's 24 kHz grid; the evaluator aligns samples on the 16 kHz reference clock. This is the 13.33 ms row in the published-results comparison. The strict FACodec pipeline above generates the separate 12.5 ms FACodec test.

```bash
python -m speechpred evaluate encodec \
  --archive data/raw/final_proj_wsj0.zip --manifest data/manifests/wsjcam0.json \
  --checkpoint runs/formal/encodec/best.pt --config configs/formal.toml \
  --protocol native --split test --output runs/formal/encodec/native \
  --device cuda --model-device cuda
```

Numerical reproduction only requires the CSV. Average the `lm` rows with equal weight per utterance.

## Direct spectral forecast

See [DIRECT_SPECTRAL_SUPPLEMENT.md](DIRECT_SPECTRAL_SUPPLEMENT.md) for the separate one-hop method, its development and confirmation protocol, archived results, and reproduction commands.
