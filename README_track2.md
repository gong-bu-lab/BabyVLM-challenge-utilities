# BabyVLM (Track 2): how to use the metadata

This guide explains what each file in the Track 2 download contains, what it is good for, and what to watch out
for. The data are automatic annotations of child-worn head-camera videos (BabyView and SAYCam). No audio or video
is included in these annotation files.

| Dataset | Videos | Children | Child age (months) | Audio (h) |
|---|---|---|---|---|
| BabyView | 6,339 | 29 | 5.8 – 36.6 | 1,126.3 |
| SAYCam | 1,875 | 3 | 6.0 – 31.8 | 478.4 |
| Total | 8,214 | 32 | 5.8 – 36.6 | 1,604.7 |

*These counts describe the current release. They will be updated if the final Track 2 selection changes.*

## Folder structure

```
videos/
├── metadata.csv          one row per video: child, age, sex, duration, audio path
├── vtc2_whisper/         <rec_id>.csv: what adults say (transcribed windows of adult speech)
│                         + CLIP scores and recaptions per window (added by another team, see below)
├── brouhaha/             <rec_id>.csv: acoustic quality (SNR, C50) every 100 ms
├── README
└── SHA256SUMS            checksums: sha256sum -c SHA256SUMS
```

Every file is named after the video it describes (`rec_id`), the same identifier as in `metadata.csv`.
All times are in seconds from the start of the video.

Quick start (Python):

```python
import pandas as pd
meta = pd.read_csv("videos/metadata.csv")
rec = meta.rec_id[0]
tx = pd.read_csv(f"videos/vtc2_whisper/{rec}.csv")     # transcribed windows
bh = pd.read_csv(f"videos/brouhaha/{rec}.csv")         # SNR / C50 every 100 ms
```

---

## 1. metadata.csv: who and when

| Column | Description |
|---|---|
| rec_id | video identifier (file name in the other folders) |
| corpus | BabyView or SAYCam |
| child_id | child identifier within the dataset |
| age_mo | child age at the recording (months, 2 decimals) |
| child_sex | male / female, from the dataset metadata |
| duration_s | video duration (s) |
| path | audio file (WAV, 16 kHz), relative to the audio folder: `<corpus>/<child_id>/<file>.wav` |

**Use it to**

- split or balance the data by child, age or corpus (e.g. age bins, held-out children);
- link annotations to the original videos or audio files.

**Watch out**

- SAYCam has only 3 children, with many videos each: split by child, not by video, to avoid leakage.
- 29 BabyView videos exist in two versions (original and `_rotated`, 6.2 h in total). Both are kept: drop one of
  each pair if you need unique content.
- `path` is relative: prefix it with the location of your audio copy.

## 2. vtc2_whisper/: what adults say

How it was made: the Voice Type Classifier (VTC 2.2) detects who speaks: key child (KCHI), other children (OCH),
female adult (FEM), male adult (MAL). Adult segments (FEM + MAL) are grouped into windows of at most 30 s and
transcribed with Whisper large-v3, language set to English, then word-aligned with WhisperX.
One row per window, sorted by time.

| Column | Description |
|---|---|
| start_s, end_s | window start and end (s) |
| automatic_transcription | transcript of the window |
| transcription_confidence_score | mean word-alignment score of the window (0 to 1) |
| speaker | VTC voice type with the most words in the window: FEM, MAL, KCHI or OCH (empty when no word could be aligned) |

**Use it to**

- get speech addressed to or heard by the child, aligned in time with the video;
- pair what is said with what is seen (e.g. frames between `start_s` and `end_s`).

**Filtering tips**

```python
tx = tx[tx.transcription_confidence_score >= 0.5]      # keep the more reliable windows
tx = tx[tx.speaker.isin(["FEM", "MAL"])]                # adult windows only (drops ~4 % KCHI/OCH windows)
```

**Watch out**

- **Adult speech only.** The key child's own speech is not transcribed on purpose. Key-child words that fall
  inside an adult window are kept; about 4 % of the windows have `speaker = KCHI` (see the filter above).
- **Windows are not utterances.** A window can hold several sentences and the short pauses between them
  (up to 30 s). If you need shorter units (e.g. for a text encoder with a length limit), split the transcript or
  use a shorter time span around the frames of interest.
- **No quality filter was applied.** Whisper can hallucinate on noise or music (typical outputs: "Thank you for
  watching", "Subtitles by…"). Use the confidence score and simple text filters if needed.
- **The score is not a correctness guarantee.** It measures how well the words align with the audio; short
  sounds ("Ah!", "Uh-huh") can get high scores.
- Transcription is forced to English: the few non-English passages left are transcribed (or translated) as English.

## 3. CLIP scores and recaptions (added by another team)

These columns are added to the existing `vtc2_whisper/<rec_id>.csv` files, so they share the same windows
(`start_s`, `end_s`) as the transcripts.

| Column | Description |
|---|---|
| *to be completed* | CLIP score: similarity between the window's transcript and the video frames (model, frames used and score definition to be added) |
| *to be completed* | recaption: automatic description of the visual scene (model and prompt to be added) |

**Use it to** *(to be completed)*

- select windows where speech and image match (high CLIP score);
- use the recaptions as an additional text description of the scene.

**Watch out** *(to be completed)*

## 4. brouhaha/: acoustic quality

Brouhaha estimates, every 100 ms over the whole video, the signal-to-noise ratio and the room reverberation.

| Column | Description |
|---|---|
| time_s | start of the 100 ms frame (s) |
| snr_db | signal-to-noise ratio (dB): higher = speech louder than the background |
| c50_db | C50 room clarity (dB): higher = less reverberation |

**Use it to**

- select or weight clean speech, e.g. windows whose mean SNR is high;
- compare recording conditions across videos, children or ages.

```python
win = tx.iloc[0]
frames = bh[(bh.time_s >= win.start_s) & (bh.time_s < win.end_s)]
mean_snr = frames.snr_db.mean()                         # SNR of one transcribed window
```

**Watch out**

- **Values cover the whole recording, speech and non-speech.** Averages over a whole video mix in silence and
  noise: compute them over speech only, e.g. inside the `vtc2_whisper` windows as above.
- Key-child speech usually has a lower SNR than adult speech: compare like with like.

## How the videos were selected

Byte-identical duplicates and videos shorter than 1 minute were removed beforehand. Then:

1. **1st language filter (BabyView):** videos from households where English was not the dominant language were
   removed (80 % threshold on the caregivers' reported metadata; n = 642).
2. **2nd language filter:** VTC + Whisper large-v3 (no language prior) on the speech of each video; videos with less
   than 80 % of their speech detected as English were removed (BabyView n = 393, SAYCam n = 5).
3. **Privacy filter (SAYCam):** videos tagged *Privacy Concern (verified)* on Databrary were removed (n = 5).
4. **No adult speech:** videos in which VTC found no adult speech were removed (n = 4).

*This section will be updated if the final Track 2 selection uses different filters.*

## Data use

The annotations derive from recordings shared under the BabyView and SAYCam (Databrary) agreements. Use them only
within the Track 2 project and do not redistribute them.
