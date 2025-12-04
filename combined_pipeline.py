# combined_pipeline.py
"""
Multimodal Event Detection wrapper for RLVS project.

Usage (in your Streamlit UI):
    from combined_pipeline import analyze_media
    result = analyze_media(temp_media_path)
    st.text(result["formatted"])    # or display blocks separately using result["details"]

Assumptions:
 - An audio_module.py exists with class AudioModule() and method analyze(input_path) -> dict
 - A video evaluation function exists: evaluate_video(video_path, model, device, frame_interval=...) -> dict
   (If your video evaluation currently lives inside a Streamlit file, move it to `video_module.py`
    so this pipeline can import it cleanly without importing the UI.)
"""

import math
import statistics
from collections import deque
from typing import Dict, Any

# adjust imports to match your project layout:
try:
    from audio_module import AudioModule
except Exception as e:
    raise ImportError("audio_module not found or failed to import. Make sure audio_module.py exists.") from e

# You said you already have evaluate_video(...) from the video module.
# Import it from the module where it lives. If you kept it in rlvs_ui.py, move the function to video_module.py
try:
    # Prefer a dedicated video module
    from video_module import evaluate_video, load_model as load_video_model
except Exception:
    # Fallback to importing from rlvs_ui if you didn't split files (not ideal for production).
    try:
        from rlvs_ui import evaluate_video, load_model as load_video_model
    except Exception:
        raise ImportError(
            "evaluate_video not found. Put your video evaluation function into video_module.py "
            "and expose evaluate_video(video_path, model, device, frame_interval=...) and load_model()."
        )

# Small in-memory temporal smoothing buffer (per-run). For production persist across time windows if needed.
SMOOTHING_WINDOW = 5  # number of recent fused scores to keep for smoothing (calls)
_smoothing_buffer = deque(maxlen=SMOOTHING_WINDOW)


class EventDetector:
    def __init__(
        self,
        video_weight: float = 0.7,
        audio_weight: float = 0.3,
        video_conf_threshold: float = 0.6,
        audio_conf_threshold: float = 0.4,
        high_risk_threshold: float = 0.8,
        moderate_risk_threshold: float = 0.5,
        smoothing_enabled: bool = True,
    ):
        # weights must sum to 1 (we'll normalize)
        s = video_weight + audio_weight
        self.video_w = video_weight / s
        self.audio_w = audio_weight / s

        # thresholds & params
        self.video_conf_threshold = video_conf_threshold
        self.audio_conf_threshold = audio_conf_threshold
        self.high_risk_threshold = high_risk_threshold
        self.moderate_risk_threshold = moderate_risk_threshold

        self.smoothing_enabled = smoothing_enabled
        # load video model once (if the video module provides that helper)
        try:
            self.video_model, self.video_device = load_video_model()
        except Exception:
            # some evaluate_video implementations expect the caller to pass model/device.
            self.video_model, self.video_device = None, None

        # instantiate audio module
        self.audio_mod = AudioModule()

    def _compute_video_score(self, video_path: str) -> Dict[str, Any]:
        """
        Calls evaluate_video and returns:
        {
          "video_active": bool,
          "fight_ratio": float,
          "frames_analyzed": int,
          "final_label": str,
          "video_confidence": float  # 0..1
        }
        """
        vid_res = evaluate_video(video_path, self.video_model, self.video_device)
        if not vid_res:
            return {
                "video_active": False,
                "fight_ratio": 0.0,
                "frames_analyzed": 0,
                "final_label": "No video detected.",
                "video_confidence": 0.0,
            }

        # expected keys from your video module: frames_analyzed, fight_ratio, nonfight_ratio, safety_score, final_label
        frames = int(vid_res.get("frames_analyzed", 0))
        fight_ratio = float(vid_res.get("fight_ratio", 0.0))
        # convert your safety_score into a confidence of the video model (0..1)
        # If your video module provides per-frame confidences, you may compute mean confidence.
        safety_score = float(vid_res.get("safety_score", 0.0)) / 100.0 if "safety_score" in vid_res else 1.0 - fight_ratio
        # heuristics for video_confidence
        # if many frames analyzed -> more confidence; also if safety_score is extreme -> more confident
        frame_factor = min(1.0, frames / 50.0)  # 50 frames -> full frame confidence
        extremeness = abs(0.5 - fight_ratio) * 2.0  # 0..1 (how far from 0.5)
        video_confidence = (0.6 * frame_factor) + (0.4 * extremeness)
        video_confidence = max(0.0, min(1.0, video_confidence))

        return {
            "video_active": True,
            "fight_ratio": fight_ratio,
            "frames_analyzed": frames,
            "final_label": vid_res.get("final_label", "SAFE"),
            "video_confidence": video_confidence,
            "raw_video_result": vid_res,
        }

    def _compute_audio_score(self, input_path: str) -> Dict[str, Any]:
        """
        Calls audio module analyze() and returns:
        {
          "audio_active": bool,
          "duration": float,
          "toxicity_prob": float,  # 0..1 (MAX across segments)
          "vocal_aggression_score": float,
          "audio_confidence": float  # 0..1
        }
        """
        audio_res = self.audio_mod.analyze(input_path)
        if not audio_res or not audio_res.get("audio_active", False):
            return {
                "audio_active": False,
                "duration": 0.0,
                "toxicity_prob": 0.0,
                "vocal_aggression_score": 0.0,
                "audio_confidence": 0.0,
            }

        duration = float(audio_res.get("duration", 0.0))
        toxicity = float(audio_res.get("toxicity_prob", 0.0))  # 0..1
        vocal_score = float(audio_res.get("vocal_aggression_score", 0.0))

        # audio confidence heuristics:
        # - longer duration -> more confident
        # - higher vocal_score or higher toxicity -> more certain
        duration_factor = min(1.0, duration / 10.0)  # 10s -> full
        signal_factor = max(vocal_score, toxicity)
        audio_confidence = 0.5 * duration_factor + 0.5 * signal_factor
        audio_confidence = max(0.0, min(1.0, audio_confidence))

        return {
            "audio_active": True,
            "duration": duration,
            "toxicity_prob": toxicity,
            "vocal_aggression_score": vocal_score,
            "audio_confidence": audio_confidence,
            "raw_audio_result": audio_res,
        }

    def fuse_scores(self, video_score: Dict[str, Any], audio_score: Dict[str, Any]) -> Dict[str, Any]:
        """
        Combine scores using weighted average, but take modality inactivity into account.
        Returns dictionary with fused_score (0..1), confidence, severity label, and details.
        """
        v_active = video_score.get("video_active", False)
        a_active = audio_score.get("audio_active", False)

        # If neither modality is active -> nothing to do
        if not v_active and not a_active:
            return {
                "fused_score": 0.0,
                "confidence": 0.0,
                "severity": "NO_DATA",
                "reason": "No audio or video detected.",
            }

        # adopt per-modality scores 0..1 where higher = more unsafe
        # video unsafe score = fight_ratio
        v_score = video_score.get("fight_ratio", 0.0) if v_active else 0.0
        a_score = audio_score.get("toxicity_prob", 0.0) if a_active else 0.0

        # If one modality missing, upweight the other (normalize)
        if v_active and a_active:
            wv, wa = self.video_w, self.audio_w
        elif v_active:
            wv, wa = 1.0, 0.0
        else:
            wv, wa = 0.0, 1.0

        fused = (wv * v_score) + (wa * a_score)

        # Confidence combination: weighted geometric mean of per-modality confidences
        v_conf = video_score.get("video_confidence", 0.0) if v_active else 0.0
        a_conf = audio_score.get("audio_confidence", 0.0) if a_active else 0.0

        # If both active -> combine; else use single
        if v_active and a_active:
            # we use weighted product then scale: (v_conf^wv)*(a_conf^wa)
            conf = (v_conf ** wv) * (a_conf ** wa)
            # scale a little by how extreme the fused score is
            conf = conf * (0.6 + 0.4 * abs(fused - 0.5) * 2.0)
        elif v_active:
            conf = v_conf
        else:
            conf = a_conf

        conf = max(0.0, min(1.0, conf))

        # Temporal smoothing (store fused into buffer)
        if self.smoothing_enabled:
            _smoothing_buffer.append(fused)
            smooth_val = float(statistics.mean(_smoothing_buffer))
        else:
            smooth_val = fused

        # severity classification using thresholds
        if smooth_val >= self.high_risk_threshold:
            severity = "HIGH"
        elif smooth_val >= self.moderate_risk_threshold:
            severity = "MODERATE"
        else:
            severity = "LOW"

        # reason text
        reason_parts = []
        if v_active:
            reason_parts.append(f"video(fight_ratio={v_score:.2f},conf={v_conf:.2f})")
        else:
            reason_parts.append("video(INACTIVE)")

        if a_active:
            reason_parts.append(f"audio(tox={a_score:.2f},vocal={audio_score.get('vocal_aggression_score',0.0):.2f},conf={a_conf:.2f})")
        else:
            reason_parts.append("audio(INACTIVE)")

        reason = " + ".join(reason_parts)

        return {
            "fused_score": float(fused),
            "smoothed_score": float(smooth_val),
            "confidence": float(conf),
            "severity": severity,
            "reason": reason,
            "weights": {"video_w": self.video_w, "audio_w": self.audio_w},
        }

    def classify_and_format(self, video_score: Dict[str, Any], audio_score: Dict[str, Any], fusion: Dict[str, Any]) -> Dict[str, Any]:
        """
        Build a formatted human-readable output and structured details.
        """
        # Overall status logic: High severity -> UNSAFE (both), Moderate -> REVIEW, Low -> SAFE
        sev = fusion["severity"]
        conf_pct = round(fusion["confidence"] * 100, 1)

        if sev == "HIGH":
            overall = "UNSAFE"
        elif sev == "MODERATE":
            overall = "REVIEW"
        elif sev == "LOW":
            # If both inactive -> NO DATA, else SAFE (audio-only / video-only)
            if not video_score.get("video_active", False) and audio_score.get("audio_active", False):
                overall = "SAFE (Audio-only)" if audio_score.get("toxicity_prob", 0.0) < 0.5 else "UNSAFE (Audio-only)"
            elif video_score.get("video_active", False) and not audio_score.get("audio_active", False):
                overall = "SAFE (Video-only)" if video_score.get("fight_ratio", 0.0) < 0.5 else "UNSAFE (Video-only)"
            else:
                overall = "SAFE"
        else:
            overall = "NO DATA"

        # formatted block similar to your requested example
        lines = []
        lines.append("Visual Analysis")
        if video_score.get("video_active", False):
            lines.append(f"Frames analyzed: {video_score['frames_analyzed']}")
            lines.append(f"Fight Ratio: {video_score['fight_ratio']:.2f}")
            lines.append(f"Final Classification: {video_score['final_label']}")
        else:
            lines.append("No video detected.")

        lines.append("")  # blank line
        lines.append("Audio Analysis")
        if audio_score.get("audio_active", False):
            lines.append(f"Duration: {audio_score['duration']:.1f}s")
            audio_label = "Unsafe" if audio_score["toxicity_prob"] >= 0.5 else "Safe"
            lines.append(f"Audio Classification: {audio_label}")
            lines.append(f"Toxicity Probability: {audio_score['toxicity_prob']*100:.1f}%")
            lines.append(f"Vocal Aggression Score: {audio_score['vocal_aggression_score']:.2f}")
        else:
            lines.append("No audio detected.")

        lines.append("") 
        # Active/inactive
        lines.append(f"Audio")
        lines.append("ACTIVE" if audio_score.get("audio_active", False) else "INACTIVE")
        lines.append("")
        lines.append("Video")
        lines.append("ACTIVE" if video_score.get("video_active", False) else "INACTIVE")
        lines.append("")
        lines.append("Confidence")
        lines.append(f"{fusion['confidence']*100:.1f}%")
        lines.append("")
        lines.append(f"Overall Status: {overall}")
        if overall.startswith("SAFE"):
            lines.append("No harmful content detected.")
        elif overall == "REVIEW":
            lines.append("Moderate risk — supervisor review recommended.")
        else:
            lines.append("Potentially harmful content detected — escalate per policy.")

        formatted = "\n".join(lines)

        return {
            "formatted": formatted,
            "overall": overall,
            "confidence": fusion["confidence"],
            "smoothed_score": fusion["smoothed_score"],
            "details": {
                "video": video_score,
                "audio": audio_score,
                "fusion": fusion,
            },
        }

    def analyze_media(self, input_path: str) -> Dict[str, Any]:
        """
        Single-call entrypoint. Returns dict with formatted result + details.
        """
        # 1) compute video score
        try:
            video_score = self._compute_video_score(input_path)
        except Exception as e:
            video_score = {"video_active": False}

        # 2) compute audio score
        try:
            audio_score = self._compute_audio_score(input_path)
        except Exception as e:
            audio_score = {"audio_active": False}

        # 3) fuse
        fusion = self.fuse_scores(video_score, audio_score)

        # 4) format
        out = self.classify_and_format(video_score, audio_score, fusion)
        return out


# convenience singleton + function for UI import
_detector = EventDetector()

def analyze_media(input_path: str) -> Dict[str, Any]:
    """
    Simple wrapper to call EventDetector.analyze_media
    """
    return _detector.analyze_media(input_path)

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        print("Usage: python combined_pipeline.py <media_path>")
    else:
        r = analyze_media(path)
        print(r["formatted"])
