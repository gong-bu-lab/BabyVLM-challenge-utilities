# BabyVLM (Track 2): semantic alignment metadata

Video–transcript alignment scores (PE-Core, CLIP B/16, SONAR) and PLM-8B recaptions for every VTC speech segment
with a transcript — ENS `BabyVLM_vtc_segments_v2026-12-08` release (BabyView + SAYCam).

| Dataset | Recordings | VTC segments | Scored segments |
|---|---|---|---|
| BabyView | 6,339 | 1,206,346 | 532,597 |
| SAYCam | 1,875 | 500,484 | 255,255 |

## Files

All files are JSON, keyed by `rec_id` (dict) or a flat list where noted.

### Scores (main deliverable)

| File | Contents |
|---|---|
| `babyview_scores.json` (1.3 GB) | Dict `rec_id → [row, ...]`. ENS's original columns unchanged, followed by score columns below. |
| `saycam_scores.json` (550 MB) | Same for SAYCam. |

### Recaptions

| File | Contents |
|---|---|
| `babyview_recaptions.json` (494 MB) | Dict `rec_id → [row, ...]`. One PLM-8B caption per scored segment. Join to scores on `segment_index`. |
| `saycam_recaptions.json` (185 MB) | Same for SAYCam. |

### Run metadata and status

| File | Contents |
|---|---|
| `babyview_run_metadata.json` | List of 25 run-metadata objects (protocol, model revisions, ENS zip SHA-256, code commit). |
| `babyview_status_clip.json` | Dict `rec_id → obj`. Per-recording CLIP-pass status: video URI, ETag, fps, frame count, code commit, timing. |
| `babyview_status_plm.json` | Dict `rec_id → obj`. Per-recording PLM-pass status. |
| `saycam_run_metadata.json` | List of 14 run-metadata objects. |
| `saycam_status_clip.json` | Dict `rec_id → obj`. CLIP-pass status. |
| `saycam_status_plm.json` | Dict `rec_id → obj`. PLM-pass status. |

### Divergence

| File | Contents |
|---|---|
| `divergence_babyview.json` | Matched-vs-shuffled JSD divergence for every score (see below). |
| `divergence_saycam.json` | Same for SAYCam. |

---

## Quick start

```python
import json

scores   = json.load(open("babyview_scores.json"))
captions = json.load(open("babyview_recaptions.json"))

rec_id = next(iter(scores))
segs   = scores[rec_id]          # list of dicts, one per VTC segment
caps   = captions[rec_id]        # list of dicts, one per scored segment

# Join on segment_index
cap_by_idx = {r["segment_index"]: r for r in caps}
for seg in segs:
    if seg["segment_status"] == "ok":
        cap = cap_by_idx[seg["segment_index"]]
        print(seg["automatic_transcription"], "→", cap["recaption"])
```

---

## Score columns (appended to ENS's original columns)

| Column | Meaning |
|---|---|
| `segment_index` | 0-based row number in ENS's file |
| `segment_status` | `ok`, or `empty_transcript` (not scored; all fields below blank) |
| `frame_timestamps_s` | JSON list: presentation times (s) of the 8 frames used for PE-Core/CLIP |
| `{pe_core,clip_b16}_score` | Mean of the 8 per-frame cosines (matched transcript) |
| `{pe_core,clip_b16}_frame_scores` | JSON list: the 8 per-frame cosines |
| `{pe_core,clip_b16}_shuffled_score`, `..._shuffled_frame_scores` | Same with the shuffled partner's transcript |
| `{pe_core,clip_b16}_pooled_score`, `..._pooled_shuffled_score` | Cosine of the mean frame embedding, matched / shuffled |
| `{pe_core,clip_b16}_text_tokens` | Transcript length in model tokens |
| `{pe_core,clip_b16}_text_truncated` | 1 if transcript was truncated to fit the model's context |
| `shuffled_partner` | `<rec_id>#<segment_index>` of the derangement partner |
| `plm_vqa_score`, `plm_vqa_shuffled_score` | Blank in this release (not computed) |
| `sonar_sts_score`, `sonar_sts_shuffled_score` | SONAR cosine between transcript and recaption, matched / shuffled |
| `video_overrun_s` | Seconds by which the segment end exceeds the last video frame |

Recaption columns: `rec_id`, `segment_index`, `start_s`, `end_s`, `recaption`,
`plm_frame_timestamps_s` (JSON list of frame times PLM saw), `recaption_attempts`.

---

## What was computed

- **Segments:** one per row of ENS's VTC CSVs (`start_s`–`end_s`). Only rows with a non-empty
  `automatic_transcription` are scored. KCHI rows and rows without words keep their row with
  `segment_status = empty_transcript` and blank score fields.
- **PE-Core (`PE-Core-bigG-14-448`) and CLIP (`ViT-B-16-quickgelu`, openai):** 8 evenly spaced frames per
  segment including both ends. `*_score` = mean of 8 per-frame cosines; `*_pooled_score` = cosine of the
  L2-normalised mean frame embedding.
- **PLM-8B recaption (`facebook/Perception-LM-8B`):** "Describe in detail what is happening in this video.",
  temperature 0.6, max 256 tokens, up to 32 frames.
- **SONAR (`text_sonar_basic_encoder`, `eng_Latn`):** cosine between transcript and recaption embeddings.
- **Shuffled baseline:** each score also computed with a different segment's transcript (seeded derangement,
  seed 42, within-corpus, text-only segments).

## Matched-vs-shuffled divergence (JSD)

| | BabyView | SAYCam |
|---|---|---|
| PE-Core, pooled | 0.0431 [0.0426, 0.0435] | 0.0500 [0.0490, 0.0509] |
| CLIP B/16, per frame | 0.0096 [0.0097, 0.0101] | 0.0156 [0.0153, 0.0158] |
| SONAR similarity | 0.0043 [0.0041, 0.0045] | 0.0064 [0.0059, 0.0067] |

Segment-level transcripts are short (median 4 words), so signal is weaker than on 30 s windows.

## Caveats

- **Overlapping segments:** VTC labels each voice separately; segments can overlap and are scored independently.
- **Video overrun:** audio times can outlast the video; frames past the end are clamped to the last frame.
- **Very short segments:** 11,102 text segments are shorter than 0.3 s — 8 frames may all be the same frame.
- **Empty recaptions:** 956 segments (0.12%) have blank recaptions after 3 PLM attempts; their `sonar_sts_*` is blank.

## Provenance

- **Code:** `ego_collection/semantic_alignment/` on branch `unified-babyvlm-challenge` of fairinternal/babyvlm.
- **Input:** `BabyVLM_vtc_segments_v2026-12-08.zip`, SHA-256
  `dbf7046fcc4a37b0dcde352eba001896fdcbf6709ef8a30adfbdf822e84de9fc`.
- **Contact:** Dongyan Lin.
