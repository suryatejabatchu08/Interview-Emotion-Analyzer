"""
scorer.py
==========
Converts raw per-frame emotion results into the three interview
signals and produces a final candidate scorecard.

Signals (same three from our earlier pipeline design):
  1. Confidence score  — % positive/composed frames
  2. Stress score      — # and intensity of stress spikes
  3. Engagement score  — tracks whether energy drops over time
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe for Flask)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple

from src.emotion_detector import (
    FrameResult, POSITIVE_EMOTIONS, STRESS_EMOTIONS, DISENGAGE_EMOTIONS
)

# Weights for final score  (must sum to 1.0)
W_CONFIDENCE  = 0.40
W_STRESS      = 0.35
W_ENGAGEMENT  = 0.25

PERSONA_COLORS = {
    "Confident":   "#1D9E75",
    "Composed":    "#378ADD",
    "Engaged":     "#7F77DD",
    "Disengaged":  "#BA7517",
    "Stressed":    "#D85A30",
    "Negative":    "#D4537E",
    "Anxious":     "#E24B4A",
}


@dataclass
class KeyMoment:
    timestamp:   float
    label:       str
    description: str
    color:       str


@dataclass
class CandidateReport:
    name:              str
    video_duration:    float          # seconds
    confidence_score:  float          # 0-100
    stress_score:      float          # 0-100  (higher = more resilient)
    engagement_score:  float          # 0-100
    overall_score:     float          # 0-100
    dominant_persona:  str
    emotion_timeline:  pd.DataFrame
    key_moments:       List[KeyMoment]
    frame_count:       int


class InterviewScorer:
    """
    Takes a list of FrameResult and computes the full scorecard.
    """

    STRESS_THRESHOLD     = 0.45   # emotion score above this = spike
    DRIFT_WINDOW_FRAC    = 0.25   # compare first vs last 25% of interview

    def score(self, results: List[FrameResult], candidate_name: str) -> CandidateReport:
        if not results:
            raise ValueError("No frame results to score.")

        df = self._to_dataframe(results)

        conf  = self._confidence_score(df)
        stress_resilience, stress_events = self._stress_score(df)
        eng   = self._engagement_score(df)

        overall = (
            W_CONFIDENCE * conf +
            W_STRESS     * stress_resilience +
            W_ENGAGEMENT * eng
        )

        key_moments = self._detect_key_moments(df, stress_events)
        persona     = self._dominant_persona(df)
        duration    = float(df["timestamp"].max())

        return CandidateReport(
            name             = candidate_name,
            video_duration   = duration,
            confidence_score = round(conf,  1),
            stress_score     = round(stress_resilience, 1),
            engagement_score = round(eng,   1),
            overall_score    = round(overall, 1),
            dominant_persona = persona,
            emotion_timeline = df,
            key_moments      = key_moments,
            frame_count      = len(results),
        )

    # ── Internal signal calculations ───────────────────────────────────────────

    def _to_dataframe(self, results: List[FrameResult]) -> pd.DataFrame:
        rows = []
        for r in results:
            row = {
                "frame_idx":  r.frame_idx,
                "timestamp":  r.timestamp,
                "dominant":   r.dominant,
                "persona":    r.persona,
                "face_found": r.face_found,
            }
            row.update(r.scores)
            rows.append(row)
        return pd.DataFrame(rows)

    def _confidence_score(self, df: pd.DataFrame) -> float:
        """% of frames where dominant emotion is positive/composed."""
        positive_frames = df["dominant"].isin(POSITIVE_EMOTIONS).sum()
        return 100.0 * positive_frames / len(df)

    def _stress_score(self, df: pd.DataFrame) -> Tuple[float, List[Dict]]:
        """
        Detect stress spikes — frames where fear/angry/disgust > threshold.
        Returns resilience score (100 = no stress) + list of spike events.
        """
        spikes = []
        stress_cols = [c for c in STRESS_EMOTIONS if c in df.columns]

        for _, row in df.iterrows():
            stress_level = sum(row.get(em, 0) for em in stress_cols)
            if stress_level > self.STRESS_THRESHOLD:
                spikes.append({
                    "timestamp": row["timestamp"],
                    "level":     stress_level,
                    "emotion":   row["dominant"],
                })

        spike_pct      = len(spikes) / len(df)
        resilience     = 100.0 * (1.0 - spike_pct)
        return resilience, spikes

    def _engagement_score(self, df: pd.DataFrame) -> float:
        """
        Compares engagement in first vs last quarter of interview.
        Drop in positive emotions = engagement drift.
        """
        n         = len(df)
        first_q   = df.iloc[: n // 4]
        last_q    = df.iloc[-n // 4 :]

        def pos_ratio(subset):
            return subset["dominant"].isin(POSITIVE_EMOTIONS).mean()

        first_pos = pos_ratio(first_q)
        last_pos  = pos_ratio(last_q)

        # If last > first: stayed engaged or improved → 100
        # If dropped significantly → lower score
        drift = first_pos - last_pos          # positive = drop
        score = 100.0 * max(0.0, 1.0 - drift * 2)
        return min(100.0, score)

    def _detect_key_moments(self, df: pd.DataFrame, stress_events: List[Dict]) -> List[KeyMoment]:
        moments = []

        # Highest confidence moment
        if "happy" in df.columns:
            peak_idx = df["happy"].idxmax()
            t = df.loc[peak_idx, "timestamp"]
            moments.append(KeyMoment(
                timestamp   = t,
                label       = "Peak confidence",
                description = "Highest positive expression in the session",
                color       = "#1D9E75",
            ))

        # First significant stress spike
        if stress_events:
            first = stress_events[0]
            moments.append(KeyMoment(
                timestamp   = first["timestamp"],
                label       = "Stress spike",
                description = f"Strong {first['emotion']} detected — possible difficult question",
                color       = "#D85A30",
            ))

        # Engagement drift check (last quarter)
        n = len(df)
        last_q = df.iloc[-n // 4:]
        drift_mask = last_q["dominant"].isin(DISENGAGE_EMOTIONS)
        if drift_mask.mean() > 0.5:
            t = float(last_q["timestamp"].iloc[0])
            moments.append(KeyMoment(
                timestamp   = t,
                label       = "Engagement drift",
                description = "Neutral/sad expressions increased in final quarter",
                color       = "#BA7517",
            ))

        return sorted(moments, key=lambda m: m.timestamp)

    def _dominant_persona(self, df: pd.DataFrame) -> str:
        return df["persona"].mode().iloc[0] if len(df) > 0 else "Unknown"


# ── Chart Generator ────────────────────────────────────────────────────────────

class ReportChartGenerator:
    """Generates all charts saved to reports/ folder."""

    def __init__(self, report_dir: Path = Path("reports")):
        self.report_dir = report_dir
        report_dir.mkdir(exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid")

    def _get_safe_filename(self, candidate_name: str) -> str:
        """Convert candidate name to safe filename (remove special chars)."""
        import re
        import time
        # Replace spaces and special chars, add timestamp for uniqueness
        safe_name = re.sub(r'[^\w\s-]', '', candidate_name).strip().replace(' ', '_')
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        return f"{safe_name}_{timestamp}"

    def generate_all(self, report: CandidateReport) -> Dict[str, str]:
        """Returns dict of chart_name → file path."""
        safe_name = self._get_safe_filename(report.name)
        paths = {}
        paths["timeline"] = self._timeline_chart(report, safe_name)
        paths["scores"]   = self._score_bars(report, safe_name)
        paths["pie"]      = self._emotion_pie(report, safe_name)
        paths["summary"]  = self._save_summary_report(report, safe_name)
        return paths

    def _timeline_chart(self, report: CandidateReport, safe_name: str = "") -> str:
        df  = report.emotion_timeline
        fig, ax = plt.subplots(figsize=(12, 4))

        emotions = ["happy", "neutral", "sad", "angry", "fear", "surprise", "disgust"]
        colors   = ["#1D9E75","#378ADD","#BA7517","#D85A30","#E24B4A","#7F77DD","#D4537E"]

        for em, col in zip(emotions, colors):
            if em in df.columns:
                ax.plot(df["timestamp"], df[em], label=em.capitalize(),
                        color=col, linewidth=1.4, alpha=0.85)

        # Mark key moments
        for km in report.key_moments:
            ax.axvline(km.timestamp, color=km.color, linewidth=1.5,
                       linestyle="--", alpha=0.7)
            ax.text(km.timestamp + 0.5, 0.92, km.label,
                    color=km.color, fontsize=8, transform=ax.get_xaxis_transform())

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Emotion score")
        ax.set_title(f"Emotion timeline — {report.name}")
        ax.legend(loc="upper right", fontsize=8, ncol=4)
        ax.set_ylim(0, 1)

        filename = f"timeline_{safe_name}.png" if safe_name else "timeline.png"
        path = str(self.report_dir / filename)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _score_bars(self, report: CandidateReport, safe_name: str = "") -> str:
        labels = ["Confidence", "Stress resilience", "Engagement", "Overall"]
        values = [
            report.confidence_score,
            report.stress_score,
            report.engagement_score,
            report.overall_score,
        ]
        colors = ["#1D9E75", "#BA7517", "#378ADD", "#7F77DD"]

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(labels, values, color=colors, height=0.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score (0-100)")
        ax.set_title(f"Interview scores — {report.name}")
        for bar, val in zip(bars, values):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", fontsize=11)

        filename = f"scores_{safe_name}.png" if safe_name else "scores.png"
        path = str(self.report_dir / filename)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _emotion_pie(self, report: CandidateReport, safe_name: str = "") -> str:
        counts  = report.emotion_timeline["dominant"].value_counts()
        colors  = [PERSONA_COLORS.get(EMOTION_TO_PERSONA(e), "#888") for e in counts.index]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(counts.values, labels=counts.index, colors=colors,
               autopct="%1.0f%%", startangle=140)
        ax.set_title(f"Emotion distribution — {report.name}")

        filename = f"emotion_pie_{safe_name}.png" if safe_name else "emotion_pie.png"
        path = str(self.report_dir / filename)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _save_summary_report(self, report: CandidateReport, safe_name: str = "") -> str:
        """Save a text summary report."""
        filename = f"report_{safe_name}.txt" if safe_name else "report.txt"
        path = str(self.report_dir / filename)

        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("INTERVIEW EMOTION ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Candidate Name: {report.name}\n")
            f.write(f"Video Duration: {report.video_duration:.1f} seconds\n")
            f.write(f"Frames Analyzed: {report.frame_count}\n")
            f.write(f"Dominant Persona: {report.dominant_persona}\n\n")

            f.write("-" * 60 + "\n")
            f.write("SCORES\n")
            f.write("-" * 60 + "\n")
            f.write(f"Confidence Score:     {report.confidence_score:6.1f} / 100\n")
            f.write(f"Stress Resilience:    {report.stress_score:6.1f} / 100\n")
            f.write(f"Engagement Score:     {report.engagement_score:6.1f} / 100\n")
            f.write("-" * 60 + "\n")
            f.write(f"OVERALL SCORE:        {report.overall_score:6.1f} / 100\n")

            if report.key_moments:
                f.write("\n" + "-" * 60 + "\n")
                f.write("KEY MOMENTS\n")
                f.write("-" * 60 + "\n")
                for km in report.key_moments:
                    mins = int(km.timestamp // 60)
                    secs = int(km.timestamp % 60)
                    f.write(f"\n  {mins:02d}:{secs:02d} - {km.label}\n")
                    f.write(f"           {km.description}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write(f"Report saved at: {path}\n")
            f.write("=" * 60 + "\n")

        return path


# helper used by pie chart
def EMOTION_TO_PERSONA(emotion: str) -> str:
    from src.emotion_detector import EMOTION_TO_PERSONA as _MAP
    return _MAP.get(emotion, "Unknown")
