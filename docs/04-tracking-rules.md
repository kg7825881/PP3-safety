# Days 7–8 — Tracking, Zones and Compliance Rules

**Goal:** turn per-frame boxes into decisions a site manager can act on: *"worker #7 has been
in the scaffold zone without a helmet for 3 seconds"*, without alerting on every noisy frame.

```
detections (conf >= 0.1)
   ├─ person ──▶ ByteTracker ──▶ Tracks (stable IDs)  ─┐
   └─ PPE (conf >= 0.25) ──────────────────────────────┼─▶ RulesEngine ─▶ PersonStatus (drawn)
                                                       │    associate       ComplianceEvent ─▶ events.jsonl
                                    zones (config) ────┘    zone + timers
```

Tracking + rules cost **0.45 ms per frame** on the CPU (synthetic clip, 150 frames), against
~6 ms for the model.

## 1. Tracking (`tracking.py`)

### Why track?
Rules need time, and time needs identity. Without IDs, "no helmet for 3 s" can't tell one
worker's 3 seconds from three workers' 1 second each.

### ByteTrack, step by step
1. **Predict:** a Kalman filter per person estimates position and velocity, so the box
   is moved to where the person should be now, before matching.
2. **Split detections** into high (≥ 0.5) and low (0.1–0.5) confidence.
3. **Round 1:** high detections ↔ all confirmed tracks, Hungarian assignment on IoU.
4. **Round 2:** low detections ↔ tracks that were active last frame. A half-hidden worker
   often scores low; this keeps their ID. Low detections never *start* tracks, so false
   positives at 0.1 do little harm.
5. **New tracks** start only from unmatched detections ≥ 0.6, as *tentative*, and are confirmed
   when matched again in the next frame. One-frame false positives never get an ID.
6. **Lost tracks** are kept 30 frames (~1 s), so someone passing behind a pillar gets the
   same ID back.

Only people are tracked. Helmets and vests are attributes of a person, attached each frame by
the rules engine. Tracking them separately would multiply IDs for no benefit.

### Key concepts
- **Kalman filter:** alternates *predict* (physics: position += velocity) and *update* (blend in
  the measurement). The Kalman gain decides the blend from how uncertain each side is. Noise is
  scaled by box size, so near (large) people may move more pixels than far ones.
- **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`): the assignment that maximizes
  total IoU. Greedy matching can steal a box from the track that needed it more.
- **Why IoU and no appearance features?** Fixed cameras, short gaps, and ~0.5 ms budget. Appearance
  re-identification (DeepSORT, BoT-SORT) helps with long occlusions and crossing paths, at the
  cost of a second neural network per person.

## 2. Rules (`rules.py`)

### 2.1 Associating PPE with people
A helmet / no_helmet box belongs to the person whose **head band** contains at least half of
it; vest / no_vest uses the **torso band**. Each PPE box goes to the single person it overlaps
most (no double counting); each person keeps the most confident box per band.

The bands were measured on **training labels**: helmet tops sit at the top of the person box
(median 1%), 95% of helmet bottoms are within 37% of the height; vests span roughly 6–32% to
47–93%. Hence head band −10% to 40% and torso band 5% to 90% of person height.

Fit on labels (`scripts/eval_association.py`), share of PPE boxes given to some person:

| | helmet | no_helmet | vest | no_vest |
|---|---|---|---|---|
| train (tuned here) | 0.973 | 0.995 | 0.999 | 0.997 |
| **val** | **0.969** | **0.983** | **0.997** | **1.000** |

### 2.2 Zones
Polygons in **normalized** coordinates (0–1), so a zone survives a resolution change. A person is
inside if their **feet** (bottom-center, clamped to the frame because feet are often cut off) are
inside. Each zone lists what it requires (e.g. a canteen zone might require nothing; a
scaffold, helmet only). No zones configured = whole frame, helmet and vest.

### 2.3 Time: from noisy frames to events
Per (person, item), a small state machine:

| Observation this frame | Effect |
|---|---|
| violation (no_helmet) | start the candidate if none; count it; cancel any "getting better" timer |
| compliant (helmet) | count it; if it lasts `clear_seconds` (1 s), close → `resolved` event if alerted |
| unknown (head not visible) | nothing; occlusion neither starts nor ends a violation |
| person leaves the zone | close (`left_zone`) |
| person unseen for `forget_seconds` (2 s) | close (`track_lost`) |

An **alert** (`violation` event) fires once, when the candidate has lasted `grace_seconds` (3 s),
the current frame shows the violation, and ≥ 60% of the frames where the item was visible showed
the violation. So a single misdetection can't alert, and a single good frame can't silence one.

**Timestamps come from the video** (frame ÷ fps) for files and from the clock for live streams.
Results on a file don't depend on how fast the machine is, and unit tests can drive time exactly.

Events are appended to `outputs/events.jsonl`, one JSON object per line, e.g.
`{"kind": "violation", "track_id": 2, "item": "helmet", "zone": "site", "timestamp_s": 3.07,
"frame_index": 92, "duration_s": 3.0, "reason": ""}`.

On screen: **red** = alert active, **orange** = violation inside the grace period, **green** =
compliant, **yellow** = some item not visible, **gray** = outside every zone. Labels read
`#7 H:NO V:ok`.

## 3. Evaluation

### 3.1 Per-person compliance on validation images
`scripts/eval_association.py`: the reference verdict per labeled person comes from running the same
association on the labels; the prediction from detector + association; people matched by IoU ≥ 0.5.
Single frames, **before** time smoothing:

| | Workers with this violation | Recall | Precision | Violation read as compliant | Compliant read as violation |
|---|---|---|---|---|---|
| no_helmet | 173 | **0.775** | **0.924** | 8 | 7 |
| no_vest | 127 | **0.724** | **0.948** | 5 | 3 |

446 of 481 people were found. For the 39 missed no_helmet verdicts: 17 had no head item detected
(unknown), 14 people were not detected at all, 8 were read as wearing a helmet. So the dominant
failure is **not seeing** the item, not mistaking it. That suits the time rules: "unknown" frames
are skipped, and an alert needs 60% of the frames where the item *was* visible. How much this helps
on real video is not yet measured.

### 3.2 Tracking on simulated camera motion
`scripts/eval_tracking.py`: no labeled video exists, so a 1280×720 window pans and zooms across
each validation image with at least 2 people (100 sequences × 60 frames, 13,500 person-boxes).
Ground truth moves with the window, so it is exact. **Limits:** people don't move relative to
each other and nobody walks behind anyone; this tests camera motion and detector flicker, not
crowds.

| Tracker | Drop | MOTA | ID switches | Same ID throughout |
|---|---|---|---|---|
| **ByteTrack (deployed)** | 0% | 0.895 | 5 | 98.1% |
| without low-score round | 0% | 0.897 | 5 | 98.1% |
| without lost-track memory | 0% | 0.901 | 6 | 97.8% |
| **ByteTrack (deployed)** | 30% | 0.615 | 22 | 94.7% |
| without low-score round | 30% | 0.614 | 22 | 94.7% |
| without lost-track memory | 30% | **0.315** | **1,575** | **4.1%** |

"Drop 30%" removes 30% of person detections at random to imitate detector flicker.

- **Lost-track memory is what keeps IDs under flicker:** without it, 1,575 ID switches instead of 22.
- **The low-score round showed no benefit here**, because this simulation has no partial occlusion,
  the case it exists for. It adds some false tracks without flicker (286 vs 158) and finds
  slightly more people (1,122 vs 1,229 misses). Kept, because occlusion is common on real sites;
  **unproven on our data**.
- MOTA drops under flicker mostly because a lost track is not *reported* during its gap (its box
  is a guess); the ID is kept, which is what the rules need.

## 4. Limitations
1. No real site video yet: grace/clear times and the tracker were never tested on real workers,
   real occlusion or crossing paths. Add clips to `data/videos/` to test.
2. Per-person evaluation uses single still images; the time rules were tested with unit tests and
   a synthetic clip, not measured against labeled alerts.
3. Bands assume upright people. Someone bending or sitting may have the helmet outside the head band
   (helmet band fit is 97%).
4. IoU-only tracking can swap IDs when two workers cross; appearance features would fix that.

## 5. Code walkthrough
- `schema.py`: new `Track`, `PersonStatus`, `ComplianceEvent`.
- `config.py`: `TrackerConfig`, `RulesConfig`, `ZoneConfig` (validated, e.g. polygon ≥ 3 points).
- `tracking.py`: `KalmanBox`, `ByteTracker.update`, `iou_matrix`, `_match`.
- `rules.py`: `band_overlap`, `associate`, `zone_of`, `RulesEngine.update` / `_close`.
- `pipeline.py`: detector at 0.1 → people to tracker, PPE ≥ 0.25 to rules → draw, log events.
- `visualize.py`: `draw_people`, `draw_zones`; HUD shows active alerts.
- `tests/test_tracking_rules.py`: 16 tests, e.g. same ID after occlusion, flicker never alerts.

## 6. Reproduce
```bash
.venv/bin/ppe-guard run -c configs/ppe.yaml -s data/videos/test_pan.mp4 --no-display --save outputs/tracked.mp4
.venv/bin/python scripts/eval_association.py
.venv/bin/python scripts/eval_tracking.py
.venv/bin/pytest
```
Zones: edit `rules.zones` in `configs/ppe.yaml` (example in the file). `--no-tracking` restores
Day 1 detection-only mode.

## 7. Interview questions
**Q: Why does the detector run at 0.1 if the model's threshold is 0.25?** ByteTrack uses weak
person boxes to keep existing IDs alive through partial occlusion. PPE boxes are still filtered at
the validated 0.25 before the rules see them.

**Q: How do you avoid alert spam?** Three layers: a grace period (3 s), a vote (≥ 60% of visible
frames must show the violation), and hysteresis (1 s of compliance to end it). Each alert fires
once and has a matching "resolved" event with its duration.

**Q: What happens when a worker is hidden for a second?** The tracker keeps the lost ID for 30
frames and the Kalman filter keeps predicting; the rules treat the missing frames as "unknown",
which neither starts nor ends a violation. They get the same ID and the same timer back.

**Q: How did you evaluate tracking without labeled video?** I simulated camera motion over labeled
images so ground truth is exact, and stated what it can't test (crowds, occlusion). The ablation
showed lost-track memory matters most; the low-score round showed no effect there, and I say so.

**Q: How did you pick the head and torso regions?** From the distribution of helmet and vest
positions inside person boxes on training labels, then checked the fit on validation (97–100%).

**Q: Why use the feet for zones?** A zone is an area of the floor. The box center of a tall worker
near a zone edge can be in the zone while they stand outside it; the feet are where they are.

**Q: Why video time instead of wall-clock time?** Processing a file at 100 FPS would otherwise make
a 3 s grace period last 0.9 s of video. Video time also makes the logic deterministic and testable.

**Q: What would you add next?** Real site footage to tune grace times, appearance features for
crossing workers, and per-zone alert routing.
