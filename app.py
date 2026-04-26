"""
app.py
=======
Flask web interface.

Run:
    python app.py

Then open http://localhost:5000 in your browser.
Upload any interview video → get the scorecard instantly.
"""

import os
import io
import base64
import cv2
import threading
import time
from pathlib import Path
from flask import Flask, request, render_template_string, redirect, url_for, Response
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.emotion_detector import EmotionDetector, EMOTION_TO_PERSONA
from src.scorer import InterviewScorer, ReportChartGenerator

app   = Flask(__name__)
UPLOAD_FOLDER = Path("uploads")
REPORT_FOLDER = Path("reports")
UPLOAD_FOLDER.mkdir(exist_ok=True)
REPORT_FOLDER.mkdir(exist_ok=True)

# Camera streaming state
camera_state = {
    "recording": False,
    "detector": EmotionDetector(sample_every=3),
    "emotion_history": {},
    "current_emotion": "neutral",
    "frame_count": 0,
    "recording_frames": [],
    "recording_fps": 25,
    "video_writer": None,
    "recording_path": None,
}

# ── HTML Template ──────────────────────────────────────────────────────────────

UPLOAD_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Interview Emotion Analyzer</title>
  <style>
    body { font-family: sans-serif; max-width: 680px; margin: 60px auto; color: #222; }
    h1   { font-size: 22px; font-weight: 500; margin-bottom: 8px; }
    p    { color: #666; font-size: 14px; }
    input[type=text] { width: 100%; padding: 10px; margin: 8px 0; border: 1px solid #ddd; border-radius: 8px; font-size: 14px; }
    input[type=file] { margin: 8px 0; }
    button { background: #1D9E75; color: white; border: none; padding: 12px 28px; border-radius: 8px; font-size: 15px; cursor: pointer; margin-top: 12px; }
    button:hover { background: #0F6E56; }
    .note { background: #f5f5f0; border-radius: 8px; padding: 12px; font-size: 13px; color: #555; margin-top: 20px; }
    .options { display: flex; gap: 16px; margin-top: 24px; }
    .option { flex: 1; }
    .option-title { font-weight: 500; margin-bottom: 8px; }
  </style>
</head>
<body>
  <h1>Interview Emotion Analyzer</h1>

  <div class="options">
    <div class="option">
      <div class="option-title">📁 Upload Video</div>
      <p style="font-size: 13px; color: #666; margin-bottom: 12px;">Analyze a recorded interview</p>
      <form method="POST" action="/analyze" enctype="multipart/form-data">
        <input type="text" name="candidate_name" placeholder="Candidate name" required>
        <br>
        <input type="file" name="video" accept="video/*" required>
        <br>
        <button type="submit">Analyze Interview</button>
      </form>
      <div class="note" style="margin-top: 12px;">
        Formats: .mp4, .avi, .mov, .mkv<br>
        ~1 min per 10 min of video
      </div>
    </div>

    <div class="option">
      <div class="option-title">📹 Live Camera</div>
      <p style="font-size: 13px; color: #666; margin-bottom: 12px;">Real-time emotion detection</p>
      <a href="/camera" style="display: inline-block; background: #378ADD; color: white; border: none; padding: 12px 28px; border-radius: 8px; font-size: 15px; cursor: pointer; text-decoration: none;">Open Camera</a>
      <div class="note" style="margin-top: 12px;">
        Live stream with emotion overlay<br>
        Record & analyze instantly
      </div>
    </div>
  </div>
</body>
</html>
"""

RESULT_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Report — {{ name }}</title>
  <style>
    body  { font-family: sans-serif; max-width: 780px; margin: 40px auto; color: #222; }
    h1    { font-size: 22px; font-weight: 500; }
    h2    { font-size: 16px; font-weight: 500; margin-top: 32px; color: #444; }
    .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }
    .card  { background: #f5f5f0; border-radius: 10px; padding: 14px; text-align: center; }
    .card .val { font-size: 28px; font-weight: 500; }
    .card .lbl { font-size: 12px; color: #888; margin-top: 4px; }
    .green  { color: #1D9E75; }
    .amber  { color: #BA7517; }
    .blue   { color: #378ADD; }
    .purple { color: #7F77DD; }
    .persona { display: inline-block; background: #EEEDFE; color: #534AB7;
               padding: 4px 14px; border-radius: 20px; font-size: 13px; }
    .moments { margin-top: 12px; }
    .moment  { display: flex; gap: 12px; align-items: flex-start; padding: 10px;
               background: #fafafa; border-radius: 8px; margin-bottom: 8px;
               border: 0.5px solid #e5e5e0; }
    .ts { font-size: 12px; color: #aaa; min-width: 42px; margin-top: 2px; }
    .dot{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; margin-top: 3px; }
    .desc { font-size: 13px; }
    .desc strong { display: block; font-weight: 500; margin-bottom: 2px; }
    img { max-width: 100%; border-radius: 10px; margin-top: 8px; }
    a   { color: #1D9E75; text-decoration: none; font-size: 14px; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <a href="/">← Analyze another</a>
  <h1 style="margin-top:16px">{{ name }}</h1>
  <p style="color:#888">Duration: {{ duration }}s &nbsp;·&nbsp; Frames analyzed: {{ frames }}</p>
  <span class="persona">{{ persona }}</span>

  <div class="cards">
    <div class="card"><div class="val green">{{ conf }}</div><div class="lbl">Confidence</div></div>
    <div class="card"><div class="val amber">{{ stress }}</div><div class="lbl">Stress resilience</div></div>
    <div class="card"><div class="val blue">{{ eng }}</div><div class="lbl">Engagement</div></div>
    <div class="card"><div class="val purple">{{ overall }}</div><div class="lbl">Overall</div></div>
  </div>

  {% if moments %}
  <h2>Key moments</h2>
  <div class="moments">
    {% for m in moments %}
    <div class="moment">
      <span class="ts">{{ m.ts }}</span>
      <span class="dot" style="background:{{ m.color }}"></span>
      <div class="desc"><strong>{{ m.label }}</strong>{{ m.desc }}</div>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <h2>Emotion timeline</h2>
  <img src="data:image/png;base64,{{ timeline_b64 }}" alt="timeline">

  <h2>Score breakdown</h2>
  <img src="data:image/png;base64,{{ scores_b64 }}" alt="scores">
</body>
</html>
"""

CAMERA_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Live Camera — Emotion Detection</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { font-family: sans-serif; background: #1a1a1a; color: white; }
    .container { display: flex; max-width: 1400px; margin: 0 auto; height: 100vh; }
    .video-section { flex: 1; display: flex; flex-direction: column; padding: 20px; }
    .stats-section { width: 320px; background: #242424; padding: 20px; border-left: 1px solid #333; overflow-y: auto; }
    video, img { max-width: 100%; height: auto; border-radius: 12px; background: #000; }
    .video-wrapper { flex: 1; display: flex; align-items: center; justify-content: center; margin-bottom: 16px; }
    .controls { display: flex; gap: 12px; margin-bottom: 16px; }
    button { padding: 12px 20px; border: none; border-radius: 8px; font-size: 14px; cursor: pointer; font-weight: 500; }
    .btn-start { background: #1D9E75; color: white; }
    .btn-start:hover { background: #0F6E56; }
    .btn-stop { background: #d32f2f; color: white; }
    .btn-stop:hover { background: #b71c1c; }
    .btn-record { background: #378ADD; color: white; }
    .btn-record:hover { background: #1976d2; }
    .stat-group { margin-bottom: 24px; }
    .stat-title { font-size: 12px; color: #999; text-transform: uppercase; margin-bottom: 8px; font-weight: 600; }
    .emotion-bar { display: flex; align-items: center; margin-bottom: 8px; }
    .emotion-label { font-size: 12px; width: 60px; }
    .emotion-progress { flex: 1; height: 6px; background: #333; border-radius: 3px; margin: 0 8px; overflow: hidden; }
    .emotion-fill { height: 100%; background: #1D9E75; transition: width 0.3s; }
    .emotion-value { font-size: 12px; width: 30px; text-align: right; color: #aaa; }
    .current-emotion { font-size: 18px; font-weight: 600; color: #1D9E75; margin-top: 8px; }
    .status { font-size: 12px; color: #999; margin-top: 8px; }
    .recording { color: #d32f2f; }
  </style>
</head>
<body>
  <div class="container">
    <div class="video-section">
      <div style="display: flex; gap: 12px; margin-bottom: 12px;">
        <h1 style="flex: 1;">Live Emotion Detection</h1>
        <button class="btn-start" onclick="startStream()">Start</button>
        <button class="btn-stop" onclick="stopStream()">Stop</button>
        <button class="btn-record" id="recordBtn" onclick="toggleRecord()">Record</button>
      </div>
      <div class="video-wrapper">
        <img id="videoStream" src="/video_feed" alt="Video stream" style="display: none;">
        <div id="noStream" style="text-align: center; color: #666;">
          <p>Click "Start" to begin streaming</p>
        </div>
      </div>
      <div style="font-size: 12px; color: #999;">
        <p>🔴 Real-time emotion detection from your webcam</p>
      </div>
    </div>

    <div class="stats-section">
      <h2 style="margin-bottom: 20px; font-size: 16px;">📊 Statistics</h2>

      <div class="stat-group">
        <div class="stat-title">Current Emotion</div>
        <div class="current-emotion" id="currentEmotion">--</div>
      </div>

      <div class="stat-group">
        <div class="stat-title">Duration per Emotion</div>
        <div id="emotionStats"></div>
      </div>

      <div class="stat-group">
        <div class="stat-title">Session Info</div>
        <div style="font-size: 12px; color: #aaa;">
          <p>Time: <span id="sessionTime">00:00</span></p>
          <p>Frames: <span id="frameCount">0</span></p>
          <p id="recordStatus" class="status">Not recording</p>
        </div>
      </div>
    </div>
  </div>

  <script>
    let streaming = false;
    let recording = false;
    let sessionStartTime = null;
    let frameCount = 0;

    function startStream() {
      streaming = true;
      document.getElementById('videoStream').style.display = 'block';
      document.getElementById('noStream').style.display = 'none';
      sessionStartTime = Date.now();
      frameCount = 0;
      updateStats();
    }

    function stopStream() {
      streaming = false;
      recording = false;
      document.getElementById('videoStream').style.display = 'none';
      document.getElementById('noStream').style.display = 'block';
      document.getElementById('recordBtn').textContent = 'Record';
      document.getElementById('recordStatus').textContent = 'Not recording';
      sessionStartTime = null;
    }

    function toggleRecord() {
      if (!streaming) return;
      recording = !recording;
      document.getElementById('recordBtn').textContent = recording ? '⏹ Stop Recording' : 'Record';
      document.getElementById('recordStatus').textContent = recording ? '🔴 Recording...' : 'Not recording';
      if (recording) {
        fetch('/start_recording');
      } else {
        fetch('/stop_recording').then(r => r.json()).then(data => {
          if (data.video_path) {
            alert('Recording saved! Ready to analyze.');
          }
        });
      }
    }

    function updateStats() {
      if (sessionStartTime) {
        let elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
        let mins = Math.floor(elapsed / 60);
        let secs = elapsed % 60;
        document.getElementById('sessionTime').textContent =
          String(mins).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
      }

      fetch('/get_emotion_stats')
        .then(r => r.json())
        .then(data => {
          document.getElementById('currentEmotion').textContent = data.current_emotion || '--';
          frameCount = data.frame_count || 0;
          document.getElementById('frameCount').textContent = frameCount;

          let html = '';
          for (let [emotion, duration] of Object.entries(data.emotion_durations || {})) {
            let percent = data.total_frames > 0 ? (duration / data.total_frames * 100) : 0;
            html += `
              <div class="emotion-bar">
                <div class="emotion-label">${emotion}</div>
                <div class="emotion-progress">
                  <div class="emotion-fill" style="width: ${percent}%"></div>
                </div>
                <div class="emotion-value">${Math.round(percent)}%</div>
              </div>
            `;
          }
          document.getElementById('emotionStats').innerHTML = html;
        });

      if (streaming) {
        setTimeout(updateStats, 500);
      }
    }
  </script>
</body>
</html>
"""

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(UPLOAD_PAGE)


@app.route("/analyze", methods=["POST"])
def analyze():
    name  = request.form.get("candidate_name", "Candidate")
    vfile = request.files.get("video")

    if not vfile:
        return "No video uploaded.", 400

    save_path = UPLOAD_FOLDER / vfile.filename
    vfile.save(str(save_path))

    # Process
    detector = EmotionDetector(sample_every=15)
    results  = detector.process_video(str(save_path))

    if not results:
        return "No faces detected in video.", 400

    scorer   = InterviewScorer()
    report   = scorer.score(results, candidate_name=name)

    chart_gen = ReportChartGenerator(report_dir=REPORT_FOLDER)
    charts    = chart_gen.generate_all(report)

    def img_b64(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()

    # Build moment list for template
    moment_ctx = []
    for km in report.key_moments:
        mins = int(km.timestamp // 60)
        secs = int(km.timestamp % 60)
        moment_ctx.append({
            "ts":    f"{mins:02d}:{secs:02d}",
            "label": km.label,
            "desc":  km.description,
            "color": km.color,
        })

    return render_template_string(
        RESULT_PAGE,
        name        = report.name,
        duration    = f"{report.video_duration:.0f}",
        frames      = report.frame_count,
        persona     = report.dominant_persona,
        conf        = f"{report.confidence_score:.0f}",
        stress      = f"{report.stress_score:.0f}",
        eng         = f"{report.engagement_score:.0f}",
        overall     = f"{report.overall_score:.0f}",
        moments     = moment_ctx,
        timeline_b64 = img_b64(charts["timeline"]),
        scores_b64   = img_b64(charts["scores"]),
    )


# ── Camera Routes ──────────────────────────────────────────────────────────────

@app.route("/camera")
def camera():
    return render_template_string(CAMERA_PAGE)


def generate_frames():
    """Generator for MJPEG stream with emotion detection overlay."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect emotions every N frames
        if frame_idx % 5 == 0:
            result = camera_state["detector"].analyze_frame(frame, frame_idx, 30)
            if result and result.face_found:
                camera_state["current_emotion"] = result.persona
                camera_state["emotion_history"][result.persona] = \
                    camera_state["emotion_history"].get(result.persona, 0) + 1

        camera_state["frame_count"] += 1

        # Draw emotion info on frame
        emotion = camera_state["current_emotion"]
        emotion_scores = camera_state["detector"]._history[-1] if camera_state["detector"]._history else {}

        # Draw semi-transparent background for text
        cv2.rectangle(frame, (10, 10), (400, 100), (0, 0, 0), -1)
        cv2.putText(frame, f"Emotion: {emotion}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   1.2, (52, 211, 153), 3)

        # Draw emotion bars
        emotions = list(EMOTION_TO_PERSONA.keys())
        for i, em in enumerate(emotions[:7]):
            score = emotion_scores.get(em, 0)
            bar_width = int(score * 200)
            y_pos = 120 + i * 25
            cv2.rectangle(frame, (20, y_pos), (20 + bar_width, y_pos + 15),
                         (52, 211, 153), -1)
            cv2.putText(frame, f"{em[:6]}: {score*100:.0f}%", (230, y_pos + 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Record if enabled
        if camera_state["recording"]:
            camera_state["recording_frames"].append(frame.copy())

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n'
               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
               frame_bytes + b'\r\n')

        frame_idx += 1

    cap.release()


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/start_recording")
def start_recording():
    camera_state["recording"] = True
    camera_state["recording_frames"] = []
    return {"status": "recording"}


@app.route("/stop_recording")
def stop_recording():
    camera_state["recording"] = False

    if not camera_state["recording_frames"]:
        return {"status": "no frames"}, 400

    # Save recording
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    video_path = UPLOAD_FOLDER / f"camera_{timestamp}.mp4"

    height, width = camera_state["recording_frames"][0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (width, height))

    for frame in camera_state["recording_frames"]:
        out.write(frame)

    out.release()
    camera_state["recording_frames"] = []

    return {"status": "saved", "video_path": str(video_path)}


@app.route("/get_emotion_stats")
def get_emotion_stats():
    total = sum(camera_state["emotion_history"].values())
    return {
        "current_emotion": camera_state["current_emotion"],
        "emotion_durations": camera_state["emotion_history"],
        "frame_count": camera_state["frame_count"],
        "total_frames": max(total, 1),
    }


if __name__ == "__main__":
    print("Starting Interview Emotion Analyzer...")
    print("Open http://localhost:5000 in your browser\n")
    app.run(debug=True, port=5000)
