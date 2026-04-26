# Interview Emotion Analyzer — Simple Version

No training. No GPU needed. Runs in 5 minutes.

## How it works

```
Video file  →  OpenCV (frame sampling)
            →  DeepFace (pretrained emotion model)
            →  Scorer (confidence + stress + engagement)
            →  Report (charts + scorecard)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Option A — Command line
```bash
python analyze.py --video interview.mp4 --name "Anil Kumar"
```

### Option B — Web browser (recommended)
```bash
python app.py
# Then open http://localhost:5000
# Upload any video → instant scorecard
```

### Option C — Live webcam
```bash
python analyze.py --webcam --name "Anil Kumar"
# Press Q to stop recording, then analysis runs automatically
```

## Output

```
====================================================
  INTERVIEW EMOTION ANALYSIS REPORT
  Candidate : Anil Kumar
  Duration  : 847s
  Persona   : Confident
====================================================
  Confidence      :  82.0 / 100
  Stress resilience:  64.0 / 100
  Engagement      :  78.0 / 100
  ─────────────────────────────────────────────────
  OVERALL SCORE   :  76.0 / 100
====================================================

  Key moments:
    02:14  [Peak confidence]   Highest positive expression in the session
    09:41  [Stress spike]      Strong fear detected — possible difficult question
    17:05  [Engagement drift]  Neutral/sad expressions increased in final quarter

  Charts saved to reports/
====================================================
```

Charts saved: `reports/timeline.png`, `reports/scores.png`, `reports/emotion_pie.png`

## Project structure

```
simple_interview_emotion/
├── src/
│   ├── emotion_detector.py   ← face detection + DeepFace emotion recognition
│   └── scorer.py             ← confidence / stress / engagement scoring + charts
├── analyze.py                ← command-line runner
├── app.py                    ← Flask web interface
├── requirements.txt
└── README.md
```

## Difference from advanced version

| | Simple | Advanced |
|---|---|---|
| Training needed | No | Yes (hours) |
| GPU required | No | Recommended |
| Modalities | Face only | Face + Voice + Text |
| Setup time | 5 min | Several hours |
| Accuracy | ~70% | ~85-90% |
| Best for | Demo, coursework, quick results | Research paper, production |
