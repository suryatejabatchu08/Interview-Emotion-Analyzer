"""
analyze.py
===========
Command-line entry point.

Usage:
    # Analyze a video file
    python analyze.py --video interview.mp4 --name "Anil Kumar"

    # Use your webcam live (press Q to stop recording)
    python analyze.py --webcam --name "Anil Kumar"

    # Faster processing (sample every 30 frames instead of 15)
    python analyze.py --video interview.mp4 --name "Anil Kumar" --sample 30
"""

import argparse
import sys
import cv2
import time
from pathlib import Path
from tqdm import tqdm

from src.emotion_detector import EmotionDetector
from src.scorer import InterviewScorer, ReportChartGenerator


def record_from_webcam(output_path: str = "webcam_interview.mp4") -> str:
    """Record from webcam until user presses Q. Saves to output_path."""
    cap    = cv2.VideoCapture(0)
    fps    = 20.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    print("Recording... Press Q to stop.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        cv2.imshow("Recording interview (press Q to stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved to {output_path}")
    return output_path


def print_report(report) -> None:
    """Print a clean scorecard to terminal."""
    bar = "=" * 52
    print(f"\n{bar}")
    print(f"  INTERVIEW EMOTION ANALYSIS REPORT")
    print(f"  Candidate : {report.name}")
    print(f"  Duration  : {report.video_duration:.0f}s")
    print(f"  Persona   : {report.dominant_persona}")
    print(bar)
    print(f"  Confidence     : {report.confidence_score:5.1f} / 100")
    print(f"  Stress resilience: {report.stress_score:5.1f} / 100")
    print(f"  Engagement     : {report.engagement_score:5.1f} / 100")
    print(f"  ─────────────────────────────────────")
    print(f"  OVERALL SCORE  : {report.overall_score:5.1f} / 100")
    print(bar)

    if report.key_moments:
        print("\n  Key moments:")
        for km in report.key_moments:
            mins  = int(km.timestamp // 60)
            secs  = int(km.timestamp % 60)
            print(f"    {mins:02d}:{secs:02d}  [{km.label}]  {km.description}")

    print(f"\n  Charts saved to reports/")
    print(bar + "\n")


def main():
    parser = argparse.ArgumentParser(description="Interview Emotion Analyzer (Simple Version)")
    parser.add_argument("--video",   type=str, help="Path to video file")
    parser.add_argument("--webcam",  action="store_true", help="Record from webcam first")
    parser.add_argument("--name",    type=str, default="Candidate", help="Candidate name")
    parser.add_argument("--sample",  type=int, default=15, help="Sample every N frames (default 15)")
    parser.add_argument("--debug",   action="store_true", help="Show frame-by-frame emotion detection")
    args = parser.parse_args()

    # ── Determine video source ─────────────────────────────────────────────────
    if args.webcam:
        video_path = record_from_webcam()
    elif args.video:
        video_path = args.video
        if not Path(video_path).exists():
            print(f"Error: video file not found: {video_path}")
            sys.exit(1)
    else:
        print("Please provide --video <path> or --webcam")
        parser.print_help()
        sys.exit(1)

    # ── Process video ──────────────────────────────────────────────────────────
    print(f"\nAnalyzing: {video_path}")
    print(f"Candidate: {args.name}")
    print("This may take a minute...\n")

    detector = EmotionDetector(sample_every=args.sample)

    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    pbar    = tqdm(total=total_frames, desc="Processing frames", unit="fr")
    results = detector.process_video(
        video_path,
        progress_cb=lambda cur, tot: pbar.update(args.sample),
    )
    pbar.close()

    if not results:
        print("No faces detected in the video. Please check the video file.")
        sys.exit(1)

    # ── Debug mode: show frame-by-frame detection ───────────────────────────────
    if args.debug:
        print("\n" + "="*80)
        print("FRAME-BY-FRAME EMOTION DETECTION (Debug Mode)")
        print("="*80)
        for i, result in enumerate(results[:20]):  # Show first 20 frames
            print(f"Frame {result.frame_idx:4d} | {result.timestamp:6.2f}s | "
                  f"Emotion: {result.dominant:10s} | Persona: {result.persona:12s} | "
                  f"Face: {'Yes' if result.face_found else 'No ':3s}")
            # Show top 3 emotions
            top_emotions = sorted(result.scores.items(), key=lambda x: x[1], reverse=True)[:3]
            scores_str = " | ".join([f"{em[:4]}: {sc*100:.0f}%" for em, sc in top_emotions])
            print(f"         Top scores: {scores_str}")
        print("="*80 + "\n")

    # ── Score + report ─────────────────────────────────────────────────────────
    scorer    = InterviewScorer()
    report    = scorer.score(results, candidate_name=args.name)

    chart_gen = ReportChartGenerator(report_dir=Path("reports"))
    chart_gen.generate_all(report)

    print_report(report)


if __name__ == "__main__":
    main()
