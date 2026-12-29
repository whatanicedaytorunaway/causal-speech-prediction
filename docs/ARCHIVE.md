# What the experiments established

[Five-page project report](../paper/main.pdf) · [Editable source](../paper/main.tex) · [Model release](https://github.com/whatanicedaytorunaway/causal-speech-prediction/releases/tag/v1.0.0)

## Findings worth keeping

1. **The join affects the forecast.** Adding 12.5 ms of true speech changed the final FACodec tuple in all 200 validation probes. A model trained to estimate the revision from past audio improved all three objective measures for all eight test speakers. Holding the forecast tokens fixed isolated a +0.1299 DNSMOS OVR gain (95% speaker bootstrap interval 0.0938 to 0.1655). This isolates the effect of decoder context at inference. [Probe](../evidence/context.csv) · [Contrasts](../evidence/contrasts.csv)
2. **Predicting spectra gave the strongest local one-hop scores.** The direct model improved STOI by 0.0624, PESQ-WB by 0.5668 and OVR by 0.3412 over harmonic forecasting with observed-error feedback on 651 paired utterances. The predictors also differ in training. The direct model's STOI of 0.8532 is close to the published 0.849, while PESQ and DNSMOS remain lower. Protocol differences prevent a claim of overall parity. [Results](../waveform/evidence/test.csv) · [Protocol](../DIRECT_SPECTRAL_SUPPLEMENT.md)
3. **A single metric hid important trade-offs.** On 40 development utterances the gain filter raised OVR from 2.743 to 2.858 while reducing PESQ-WB from 2.707 to 2.586. With a larger attention model, additional training improved PESQ-WB but lowered OVR. These observations motivated evaluating multiple measures together. [Filter](../waveform/evidence/control.csv) · [Attention](../waveform/evidence/attention.csv)
4. **Longer forecasts changed the ranking.** At 200 ms EnCodec led on STOI and FACodec led on OVR. Both language models beat repetition on STOI and lost on PESQ-WB. A one-hop score cannot predict performance across a long rollout. [Block results](../evidence/block_scores.csv)

## Six inference checkpoints

From the repository root, in the [full environment](../REPRODUCING.md), use GitHub CLI to download the published checkpoints.

```bash
gh release download v1.0.0 -D checkpoints
python -m archive.verify checkpoints
python archive/summary.py
```

The verifier checks [SHA-256 digests](SHA256SUMS), loads each model strictly on CPU and compares incremental and offline spectral forecasts on synthetic input. The synthetic check exercises implementation consistency only.

| Files | Meaning | Provenance |
| --- | --- | --- |
| `encodec-lm.pt`, `facodec-lm.pt` | Discrete LMs, epoch 35 | Original [block checkpoints](../evidence/block_protocol.json) |
| `token.pt`, `emb.pt`, `repair.pt` | One-hop FACodec predictors, epochs 28, 32 and 29 | Inference exports from the [frozen originals](../evidence/frozen.json). Each contains the validation-selected `weights` and epoch `at`. Removing optimizer and training state changes file hashes. |
| `spectral.pt` | Direct spectral predictor | Original [selected blend](../waveform/evidence/system.json), available for evaluation with `--weights checkpoints/spectral.pt` |

See [the loader](../archive/verify.py) for exact model constructors. The one-hop exports are intended for inference and cannot resume training. Raw audio and third-party pretrained weights are excluded. Full audio evaluation still requires authorized data access. The harmonic comparator and exploratory models are preserved as measurements only.

## Incremental CPU inference

The [incremental implementation](../archive/verify.py) caches delayed channels after a 27-hop initialization. Later steps process six observed hops with cached activations. The gain filter still sees the past second. With the original archive and manifest prepared, run `python -m archive.verify checkpoints --dev` to compare forecasts on the 40 development utterances.

The [original timing trace](../archive/timing.jsonl) covers 18,214 forecasts, including 40 initializations. An independent replay with the released spectral weights matched all 18,214 offline forecasts exactly. The original median steady-state latency was 1.71 ms using two CPU threads. A second run measured 1.70 ms at the median and two steps above 12.5 ms. Audio I/O was excluded. These figures offer no hard real-time guarantee.
