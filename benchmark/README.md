# Whisper vs Cohere Transcribe 2.0 — French benchmark

`compare_asr.py` transcribes a set of audio files with several speech recognition models,
on GPU and/or CPU, and compares their accuracy (WER/CER against a reference transcript)
and their speed (real-time factor).

| Engine name        | Model                                                           | Notes |
|--------------------|-----------------------------------------------------------------|-------|
| `whisper-turbo`    | Whisper large-v3-turbo (faster-whisper)                         | noScribe's "precise" model, same settings as noScribe (beam 5, VAD, prompt) |
| `whisper-large-v3` | Whisper large-v3 (faster-whisper)                               | optional |
| `cohere`           | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) | |
| `cohere-nano`      | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) | candidate for computers without a GPU |

Cohere is tested in both of its transcript modes: `verbatim` (keeps hesitations) and `clean`.

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv-bench
.\.venv-bench\Scripts\activate
pip install -r benchmark\requirements-bench.txt
```

`requirements-bench.txt` installs `transformers>=5.27`, the first release with Cohere Transcribe 2.0. Don't add the `[torch,audio]` extras to the transformers install: they replace the CUDA build of torch with a CPU-only one.

On a machine without an NVIDIA GPU, change the index URL in `requirements-bench.txt` to
`https://download.pytorch.org/whl/cpu` and run with `--devices cpu`.

Models are downloaded from Hugging Face on first use (Whisper turbo ≈ 1.6 GB, large-v3 ≈ 3 GB,
Cohere 2B ≈ 4.3 GB, Nano ≈ 1 GB). The load time reported for the first run
includes this download; run twice to get the real load time.

**Memory:** Cohere 2B on CPU runs in float32 and needs about 9 GB of free RAM; on a 16 GB laptop,
close other applications or test only `cohere-nano` on CPU.

## Preparing the samples

Put the audio files in one folder. For each file you want scored, add a reference
transcript with the same name and a `.txt` extension (UTF-8):

```
samples/
  entretien_01.mp3
  entretien_01.txt
  entretien_02.wav
  entretien_02.txt
```

The reference should be an exact, hand-corrected transcript. Before scoring, both
reference and model output are normalised the same way:

* lowercase, apostrophes unified, punctuation and hyphens removed;
* annotations in `[...]`, `(...)` or `<...>` removed (e.g. `[rires]`, `(inaudible)`);
* timestamps like `00:12:34` removed;
* speaker labels at the start of a line removed (`Enquêteur :`, `E :`, `Interviewé 2 :`,
  `SPEAKER_01:`); disable with `--no-strip-speakers`.

Check `<name>.reference_normalized.txt` in the results folder to see exactly what the
models are compared against.

Two error rates are reported:

* **WER**: all words count, including hesitations. Write the hesitations you hear
  (euh, ben, hein…) in the reference if you want this to be meaningful.
* **WER w/o fillers**: hesitations (euh, hum, ben, bah, hein, ouais…) are removed from both
  sides. This is the fairest comparison between Cohere `clean`, Cohere `verbatim` and Whisper.

Known limitations of WER: numbers written as digits vs words (`23` vs `vingt-trois`) count as
errors; spelling variants (`ok`/`okay`) too. Read the transcripts themselves as well — the
kind of errors (names, invented sentences, missing passages) matters more than a few points of WER.

## Running

```powershell
# Default: whisper-turbo, cohere, cohere-nano, on GPU then CPU
python benchmark\compare_asr.py --audio-dir samples

# GPU only, include Whisper large-v3
python benchmark\compare_asr.py --audio-dir samples --devices cuda --engines whisper-turbo,whisper-large-v3,cohere,cohere-nano

# CPU speed test on the first 2 minutes of each file only (what a student laptop would get)
python benchmark\compare_asr.py --audio-dir samples --devices cpu --cpu-limit-seconds 120
```

Useful options: `--cpu-threads N` (default 4, like noScribe), `--cohere-modes clean`,
`--whisper-disfluencies` (noScribe's "include disfluencies" prompt), `--cohere-beams 4`,
`--cohere-cpu-dtype bfloat16` (faster on recent CPUs that support it).

## Output

`benchmark/results/<date-time>/`:

* `summary.md`: average per engine/device (weighted by audio duration) and per-file table;
* `results.csv`: the same data, for a spreadsheet;
* `<file>.<engine>.<variant>.<device>.txt`: each transcript.

**RTF** (real-time factor) = processing time ÷ audio duration. 0.1 means one hour of
audio takes 6 minutes; above 1 is slower than real time. Model loading time is reported
separately and not included.

## Public test sets (SUMM-RE, CFPP2000)

`prepare_datasets.py` cuts excerpts with exact references from two public corpora:

* **SUMM-RE** (CC BY-SA 4.0): spontaneous meetings, one microphone per participant. Download a few
  parquet files of the **test** split from https://huggingface.co/datasets/linagora/SUMM-RE
  (`data/test/test-000NN-of-00028.parquet`, ~450 MB each). The train split was transcribed by
  Whisper: never use it as a reference.
* **CFPP2000**: non-directive interviews about Paris. `CFPP.zip` (2.5 GB) from
  https://huggingface.co/datasets/datasets-CNRS/CFPP. Free use **provided that any work using it
  cites** http://cfpp2000.univ-paris3.fr/ and Branca-Rosoff S., Fleury S., Lefeuvre F., Pires M.
  (2012), "Discours sur la ville. Présentation du Corpus de Français Parlé Parisien des années 2000".

```powershell
python benchmark\prepare_datasets.py summre <folder with parquet files> bench_sets\summre --count 8
python benchmark\prepare_datasets.py cfpp <path to CFPP.zip> bench_sets\cfpp --count 8
python benchmark\compare_asr.py --audio-dir bench_sets\summre --out bench_results\summre_gpu --devices cuda
python benchmark\aggregate.py bench_results\summre_gpu bench_results\summre_cpu --out bench_results\overview.md
```

Excerpts are cut on transcript boundaries. Overlapping speech and passages marked inaudible
(CFPP) are avoided; SUMM-RE windows are chosen where the participant speaks most (other people's
voices can bleed into a participant's microphone). Transcription conventions of both corpora
(SPPAS markers, `du_coup`, `concierge(s)`…) are converted to plain text.

`make_excerpts.py` does the same for your own recordings (without reference: write it yourself).

## int8 on CPU (`cohere-int8`, `cohere-nano-int8`)

Linear layers quantized to int8 with PyTorch dynamic quantization after loading in bfloat16.
First results: for the 2B model, peak RAM is still 5–6 GB (the bf16 load) and on one CFPP excerpt
it returned an empty transcript. Nano in float32 is currently the better CPU option.
