"""
TESTING GUIDE - Real Emotion Detection Testing
================================================

The synthetic test videos won't work because DeepFace needs REAL faces.
Use the camera feature instead!

QUICK TEST WORKFLOW:
====================

1. Start the app:
   python app.py

2. Open browser: http://localhost:5000/camera

3. Run through these test scenarios (5 sec each):

   TEST 1 - CONFIDENCE (Should score ~100)
   ────────────────────
   - Smile genuinely
   - Maintain eye contact
   - Relaxed posture
   Expected: "Confident" label
   
   TEST 2 - STRESS (Should lower stress score)
   ──────────────────
   - Frown or angry face
   - Furrow your brow
   - Tense jaw
   Expected: "Stressed" label, red bars increase
   
   TEST 3 - ANXIETY (Should lower stress score further)
   ─────────────────
   - Wide eyes
   - Raised eyebrows
   - Open mouth (O-shape)
   Expected: "Anxious" label
   
   TEST 4 - DISENGAGEMENT (Should lower engagement score)
   ──────────────────────
   - Neutral/sad face
   - Look away
   - Slouch
   Expected: "Disengaged" label, orange bars

4. Record the session and upload to analyze

EXPECTED RESULTS FOR MIXED SESSION:
===================================

If you transition:
  Happy (0:00-0:05) → Angry (0:05-0:10) → Sad (0:10-0:15) → Neutral (0:15-0:20)

Expected scores:
  - Confidence: ~50 (25% happy + 75% other)
  - Stress: ~60 (stress spike in middle)
  - Engagement: ~40-50 (disengagement at end)
  - Overall: ~50-60


HOW THE SCORING WORKS:
======================

1. CONFIDENCE SCORE = % time in (happy + neutral + surprise)
2. STRESS SCORE = 100 - % of frames with stress spikes
3. ENGAGEMENT SCORE = First quarter confidence vs last quarter
4. OVERALL = 40% confidence + 35% stress + 25% engagement

FRAME-BY-FRAME DEBUG:
====================

To see what emotions are detected, add this to emotion_detector.py:

    # In analyze_frame() after detecting emotion:
    print(f"Frame {frame_idx}: {dominant} ({persona}) | scores: {scores}")

Then run: python analyze.py --video <path> --name "Test"
"""
