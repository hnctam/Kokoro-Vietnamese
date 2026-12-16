# Vietnamese Phoneme Frontend Improvements for Kokoro

This note summarizes the Vietnamese phoneme work implemented for Kokoro
Vietnamese. It is intended as a technical basis for writing a paper comparing
this frontend with an espeak-style Vietnamese frontend.

## Objective

The goal was not only to replace the G2P backend, but to build a consistent
Vietnamese phoneme frontend for the full TTS pipeline:

- dataset preprocessing
- StyleTTS2 training lists
- TensorBoard preview synthesis
- Gradio checkpoint testing
- packaged inference

The main design constraint is that Kokoro has a fixed text vocabulary. A
Vietnamese frontend therefore needs two layers:

1. A Vietnamese-aware G2P engine.
2. A Kokoro-compatible adapter that preserves Vietnamese contrasts before
   mapping symbols into the Kokoro vocabulary.

## Frontend Architecture

The implemented flow is:

```text
Vietnamese text
  -> vig2p / sea-g2p based Vietnamese G2P
  -> contrast-preserving Kokoro vocab adapter
  -> Kokoro/StyleTTS2 text tokens
```

The same frontend is used across training and inference. This avoids a common
failure mode where training data is phonemized one way, while Gradio or packaged
inference uses another frontend.

Implemented entrypoints include:

- `scripts/prepare_vietnamese_dataset.py`
- `scripts/audit_vietnamese_frontend.py`
- `StyleTTS2/kokoro_tb_utils.py`
- `kokoro/kokoro/pipeline.py`
- `src/kokoro_vietnamese/core.py`

## Why Not Plain Espeak-Vi

An espeak-style frontend can be useful as a baseline, but it is not enough for
this Kokoro Vietnamese setup for three reasons:

1. Vietnamese contrasts can collapse after mapping into Kokoro's constrained
   vocabulary.
2. Tone needs to remain explicit in the text token stream.
3. Mixed Vietnamese and English text needs controlled behavior rather than a
   blanket Vietnamese rewrite.

The implemented frontend therefore focuses on preserving contrast before
vocabulary adaptation.

## Kokoro Vocabulary Adapter

The adapter maps G2P output into symbols supported by Kokoro.

Core mappings:

```text
tʃ  -> ʧ
e-  -> æ
1/7 -> →
2   -> ↘
3/ɜ -> ↗
4   -> ↓
5   -> ʔ↗
6   -> ʔ↓
ɗ   -> d
ʐ   -> ʒ
đ   -> d
–   -> —
```

Cleanup rules:

```text
strip leftover: -, ', ’, ‘, ̪, ̩
remove unsupported: *
replace unsupported separators: /, &
```

The important detail is that these mappings are not applied as blind cleanup
only. Orthographic context is used first where needed, so that important
Vietnamese contrasts are not lost.

## Preserved Vietnamese Contrasts

### `t` vs `th`

The original bug that exposed this issue was:

```text
tường nhà khách
```

being pronounced too close to:

```text
thường nhà khách
```

The frontend now preserves the onset contrast:

```text
tường  -> tˈyə↘ŋ
thường -> θˈyə↘ŋ

teo  -> tˈɛw
theo -> θˈɛw
```

The rule also works for unaccented Vietnamese words such as `theo`.

### `tr` vs `ch`

The frontend preserves the orthographic onset distinction:

```text
tr -> ʈʂ
ch -> ʧ
```

Examples:

```text
trước -> ʈʂˈyə↗c
chước -> ʧˈyə↗c
```

Regression pairs include:

```text
trước/chước
trúng/chúng
trị/chị
trắc/chắc
```

### `s` vs `x`

The frontend avoids collapsing Vietnamese `s` and `x`:

```text
Vietnamese s -> ʂ
Vietnamese x -> s
```

Examples:

```text
số   -> ʂˈo↗
xố   -> sˈo↗

sinh -> ʂˈiɲ
xinh -> sˈiɲ

sao  -> ʂˈaːw
xao  -> sˈaːw
```

There is an English guard for obvious non-Vietnamese `s` clusters, so words such
as `start` and `style` remain:

```text
start -> stˈɑːɹt
style -> stˈaɪl
```

### `gi` vs `d`

The frontend preserves `gi` and `d` as separate onsets:

```text
gi -> ʝ
d  -> z
```

Examples:

```text
giải -> ʝˈaː↓j
dải  -> zˈaː↓j

gia -> ʝˈaː
da  -> zˈaː
```

### Vowel Contrast From `e-`

The raw G2P output can use `e-` for a vowel contrast that would be lost if `-`
were stripped too early. The adapter maps:

```text
e- -> æ
```

Examples:

```text
cách -> kˈæ↗c
kếch -> kˈe↗c

mạnh -> mˈæʔ↓ɲ
mệnh -> mˈeʔ↓ɲ
```

## Tone Encoding

Vietnamese tones are kept as explicit text tokens rather than removed.

Current tone mapping:

```text
1/7 -> →
2   -> ↘
3/ɜ -> ↗
4   -> ↓
5   -> ʔ↗
6   -> ʔ↓
```

Examples:

```text
tường -> tˈyə↘ŋ
trước -> ʈʂˈyə↗c
mạnh  -> mˈæʔ↓ɲ
```

This gives the text encoder a direct representation of Vietnamese lexical tone.

## Mixed Vietnamese and English Text

The frontend includes safeguards for mixed-language input. It avoids rewriting
obvious English words as Vietnamese phonemes.

Example:

```text
team start heart don't
```

becomes:

```text
tˈiːm stˈɑːɹt hˈɑːɹt dˈoʊnt
```

It does not incorrectly produce `θˈiːm` for `team`, nor rewrite `start` into a
Vietnamese `s/th` sequence.

Punctuation normalization also prevents unsupported symbols from entering the
training phoneme stream:

```text
don’t -> normalized apostrophe behavior
–     -> —
*, /, & are removed or converted safely
```

## Dataset Audit

An audit script was added to detect frontend problems before GPU training:

```bash
python scripts/audit_vietnamese_frontend.py \
  --metadata metadata.csv \
  --fail-on-minimal-pairs \
  --fail-on-adapter-collisions
```

The audit checks:

- unknown symbols outside Kokoro vocabulary
- minimal-pair collapse
- adapter-induced phoneme collisions
- same-phoneme groups in the dataset vocabulary

Default minimal pairs include:

```text
tường/thường
tơ/thơ
cách/kếch
mạnh/mệnh
lạnh/lệnh
bạch/bệch
cành/kềnh
ngách/nghếch
đanh/đênh
gành/ghềnh
trước/chước
trúng/chúng
trị/chị
trắc/chắc
số/xố
sử/xử
sếp/xếp
giải/dải
gì/dì
gia/da
```

This audit is designed to catch silent frontend errors before long training
runs.

## Regression Tests

The frontend is covered by tests for:

- `t/th` contrast
- unaccented `t/th` words
- `tr/ch` contrast
- `s/x` contrast
- `gi/d` contrast
- `e-/e` vowel contrast
- tone-token mapping
- mixed Vietnamese/English text
- unsupported punctuation cleanup
- consistency across preprocess, TensorBoard preview, Gradio, and inference

Representative expected outputs:

```text
tường nhà khách  -> tˈyə↘ŋ ɲˈaː↘ xˈæ↗c
thường nhà khách -> θˈyə↘ŋ ɲˈaː↘ xˈæ↗c

trước -> ʈʂˈyə↗c
chước -> ʧˈyə↗c

sinh -> ʂˈiɲ
xinh -> sˈiɲ

giải -> ʝˈaː↓j
dải  -> zˈaː↓j
```

## Paper-Ready Summary

The proposed frontend replaces an espeak-style Vietnamese frontend with a
Vietnamese-specific G2P plus a Kokoro-compatible adapter. The adapter preserves
Vietnamese onset, vowel, and tone contrasts before mapping into Kokoro's fixed
symbol inventory. In particular, it prevents collapse of `t/th`, `tr/ch`,
`s/x`, `gi/d`, and selected `e-/e` vowel contrasts, while encoding Vietnamese
tones as explicit text tokens. A dataset-level audit detects minimal-pair
collapse, unknown vocabulary symbols, and adapter-induced collisions before
training.

## Claims That Are Supported by Implementation

Supported claims:

- the frontend is consistent between training and inference
- Vietnamese lexical tone is preserved as explicit token information
- several Vietnamese minimal-pair contrasts are preserved by construction
- the adapter is Kokoro-vocabulary-compatible
- the audit can detect minimal-pair collapse before training

Claims that require separate experiments:

- MOS improvement over espeak
- speaker similarity improvement
- WER/CER improvement
- prosody improvement measured by objective metrics
- statistically significant preference in listening tests

## Unaccented Vietnamese Words Read as English (fix 2026-12-15)

### Symptom

Some unaccented Vietnamese words were pronounced as English:

```text
do  -> dˈuː  (English "do")      expected zˈɔ
me  -> mˈiː  (English "me")      expected mˈɛ     (e.g. "hàng me")
```

### Root cause

`vig2p` phonemizes one word at a time. The `sea_g2p` backend is a
Vietnamese/English code-switching engine that picks the language from the
surrounding words. A lone unaccented token that is also an English word falls
into the English lexicon. The same word inside a Vietnamese sentence is
correct, so the failure is context loss, not a missing rule.

### Fix

`src/kokoro_vietnamese/vi_g2p.py` wraps the backend. Each word is phonemized as
`tôi <word>` and the phonemes of `tôi` are dropped. Genuine English words keep
English phonemes (`start`, `team`, `hello`, `don't`). All entrypoints now use
`create_vi_g2p()`: dataset preparation, TensorBoard preview, `KPipeline`
(`lang_code='v'`), `kokoro_vietnamese.phonemize`, and the frontend audit.

Not yet updated: `scripts/modal_vietnamese_larvoice_train.py` and
`scripts/modal_vietnamese_100h_train.py` install `vig2p` from PyPI and do not
use the wrapper.

### Words to re-test (verify by listening)

Automatic phoneme check (must print `0 word(s) wrong`):

```bash
python scripts/verify_ambiguous_words.py
```

Listening check. Expected phonemes after the fix:

| Word | Before | After | Example sentence | In training data? |
|---|---|---|---|---|
| do | dˈuː | zˈɔ | Do trời mưa nên chúng tôi ở nhà. | no |
| me | mˈiː | mˈɛ | Hàng lá me bay nhẹ trong gió. | yes, 3 rows |
| to | tuː | tˈɔ | Con voi rất to. | no |
| no | nˈoʊ | nˈɔ | Ăn no rồi mới đi. | no |
| so | sˈoʊ | ʂˈɔ | Hôm nay tốt hơn so với hôm qua. | yes, 1 row |
| can | kˈæn | kˈaːn | Anh ấy can em đừng đi. | no |
| an | æn | ˈaːn | Chúc bạn bình an. | yes, 1 row |
| ban | bˈæn | bˈaːn | Ban đầu tôi thấy khó. | yes, 4 rows |
| bay | bˈeɪ | bˈaj | Chim bay trên trời. | yes, 4 rows |
| sang | sˈæŋ | ʂˈaːŋ | Chuyển sang màu vàng. | yes, 2 rows |
| bang | bˈæŋ | bˈaːŋ | Bang California ở phía tây nước Mỹ. | yes, 1 row |
| non | nˈɑːn | nˈɔn | Núi non hùng vĩ. | yes, 1 row |
| he, be, de, the | English | hˈɛ, bˈɛ, zˈɛ, θˈɛ | Mùa he nắng gắt. | no |

Checklist for the listening test, with the model after retraining:

- `do`, `me`, `to`, `no`, `so` in a short phrase and inside a long sentence
- minimal pairs against accented words: `do`/`dò`, `me`/`mẹ`/`mê`, `to`/`tò`, `so`/`sờ`
- English words must stay English: `team`, `start`, `hello`, `don't`
- regression: `tường/thường`, `trước/chước`, `sinh/xinh`, `giải/dải`

The candidate list was found by brute force over about 3,000 Vietnamese-shaped
syllables, and 193 of them change phonemes. Most are rare. The high-risk ones
(common words) are in the table above. The full set also includes: `ac am ap at
bac bach bat ben bet bien boc bop but cac cam cap cat chao chap cop cot cup dac
dam dat day dep det dia diet dip dot ec ep et gang gap gay go gong gop got gun
gut hat hep het hi him hip hoc hoe hop hut ich im in it kan kit lac lap lat lay
lec leo let lien lip lit loan loc lot luc lung mach man mat may met mit moc mom
mop mot mum my nach nap nat neo net nip not nut oc on op ot pa pac pan pap pat
pet phat pit pong pot quit rac rat ret rip roc rot sac sap sat say sep set sich
sin sit soap soc son sum sun sup tac tan tap tec tech ten than that them then
thin tip tit toc toe ton tot trac trap u uc un up ut uu vac van vat vet via viet
vin voc y`. Many are not real words, so only spot-check the ones you use.

### Is retraining needed?

Short answer: yes for the words that appear in the training data, no full
retrain from scratch.

- The current checkpoints (`output/epoch_2nd_0000{7,8}.pth`) were trained on
  lists produced by the buggy frontend. In `data/minh_thu` (244 utterances),
  14 utterance rows contain an affected word, 6% of the data:
  - `me` (3 rows, all "lá me bay") was labeled `mˈiː`, and `bay` in the same
    rows was labeled `bˈeɪ`. The model learned the wrong audio-to-phoneme
    link for these.
  - `ban`, `an`, `sang`, `bang`, `non`, `so` and `bay` elsewhere had English
    phonemes too.
- `do` is not in the training data at all, so it was wrong only at inference.
  The frontend fix alone should be enough. The model has seen `zˈɔ` through
  `dò`, `gì`, etc.
- Inference-only fix: correct for `do`, `to`, `no`, `can`, `he`, `be`, `de`,
  `the`. For `me`, `bay`, `ban`, `an`, `sang`, `bang`, `non`, `so` the model
  may still carry the wrong association, so verify by listening first.

Recommended order (judgement, not yet tested):

1. Run `python scripts/verify_ambiguous_words.py`.
2. Synthesize the checklist above with the current model. If `me`/`bay`/`ban`
   are still wrong, go to step 3.
3. Re-run `scripts/prepare_vietnamese_dataset.py` so the lists use the new
   phonemes.
4. Continue Stage 2 from `epoch_2nd_00008.pth` for a few epochs. A full
   Stage 1 retrain is not needed because only 6% of the rows changed and the
   change is in text tokens.
5. Add the new recordings below, then repeat the listening test.

### Audio to add

The dataset has no recording for `do`, `to`, `no`, `can`, `he`, `be`, `de`,
`the`, and only 3 rows for `me`, all in the same phrase. Existing recordings
that contain affected words (all under `data/minh_thu/`):

| Word | Recordings |
|---|---|
| me, bay | voice/MT0002/MT0002_SG002.wav, voice/MT0005/MT0005_SG002.wav, voice/MT0005/MT0005_SG012.wav |
| bay | voice/MT0002/MT0002_SG004.wav |
| ban | voice/MT0006/MT0006_SG014.wav, voice/MT0010/MT0010_SG002.wav, voice/MT0018/MT0018_SG004.wav, voice/MT0020/MT0020_SG015.wav |
| an | voice/MT0006/MT0006_SG017.wav |
| sang | voice/MT0009/MT0009_SG001.wav, voice/MT0017/MT0017_SG007.wav |
| bang | voice/MT0015/MT0015_SG008.wav |
| non | voice/MT0017/MT0017_SG010.wav |
| so | voice/MT0018/MT0018_SG011.wav |

New audio still needs to be recorded. The script is in
`data/minh_thu/recording_script_ambiguous_words.txt` (`word|sentence`, 33
sentences, at least 3 per high-risk word). After recording, append rows to
`metadata_pipe.txt` in the `path|text|speaker` format and re-run dataset
preparation. Record a few sentences per word and use more than one speaker if
possible, so the model does not tie the word to a single voice.
