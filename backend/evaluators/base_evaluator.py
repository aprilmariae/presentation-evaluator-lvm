"""
Base Evaluator Abstract Class

Defines the interface and data structures for all presentation evaluators.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from abc import ABC, abstractmethod


class EvaluationDimension(Enum):
    """Evaluation dimensions for presentation assessment."""
    CONTENT_QUALITY = "Content Quality"
    DELIVERY_COMMUNICATION = "Delivery & Communication"
    VISUAL_ENGAGEMENT = "Visual Engagement"
    SLIDE_QUALITY = "Slide Quality"
    SPEECH_SLIDE_ALIGNMENT = "Speech-Slide Alignment"
    ORGANIZATION_TIME_MANAGEMENT = "Organization & Time Management"


@dataclass
class DimensionFeedback:
    """Structured feedback for a single evaluation dimension."""
    dimension: EvaluationDimension
    score: float  # 0-100
    feedback: str  # Main feedback text
    strengths: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    reasoning: str = ""  # Explanation of scoring


@dataclass
class CrossModalInsights:
    """Cross-modal analysis insights from video, audio, and slides."""
    speech_slide_alignment: float  # 0-1 correlation score
    engagement_score: float  # 0-1 engagement level
    pacing_assessment: str  # "Excellent", "Good", "Needs Improvement"
    eye_contact_observed: bool
    gesture_quality: str
    slide_clarity: str
    speech_clarity: str
    timing_observations: str = ""
    overall_coherence: float = 0.0  # 0-1


@dataclass
class EvaluationResult:
    """Complete evaluation result with all dimensions and insights."""
    student_name: str
    overall_score: float  # 0-100
    dimensions: List[DimensionFeedback]
    cross_modal_insights: CrossModalInsights
    recommendations: List[str] = field(default_factory=list)
    model_provider: str = "unknown"
    timestamp: str = ""
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert result to dictionary for JSON serialization."""
        return {
            "student_name": self.student_name,
            "overall_score": round(self.overall_score, 2),
            "dimensions": [
                {
                    "name": dim.dimension.value,
                    "score": round(dim.score, 2),
                    "feedback": dim.feedback,
                    "strengths": dim.strengths,
                    "improvements": dim.improvements,
                    "reasoning": dim.reasoning
                }
                for dim in self.dimensions
            ],
            "cross_modal_insights": {
                "speech_slide_alignment": round(self.cross_modal_insights.speech_slide_alignment, 2),
                "engagement_score": round(self.cross_modal_insights.engagement_score, 2),
                "pacing_assessment": self.cross_modal_insights.pacing_assessment,
                "eye_contact_observed": self.cross_modal_insights.eye_contact_observed,
                "gesture_quality": self.cross_modal_insights.gesture_quality,
                "slide_clarity": self.cross_modal_insights.slide_clarity,
                "speech_clarity": self.cross_modal_insights.speech_clarity,
                "timing_observations": self.cross_modal_insights.timing_observations,
                "overall_coherence": round(self.cross_modal_insights.overall_coherence, 2)
            },
            "recommendations": self.recommendations,
            "model_provider": self.model_provider,
            "timestamp": self.timestamp
        }


class BaseEvaluator(ABC):
    """Abstract base class for presentation evaluators."""

    def __init__(self, model_config: Optional[Dict] = None):
        """Initialize evaluator with optional model configuration."""
        self.model_config = model_config or {}
        self.default_rubric = self._create_default_rubric()

    @staticmethod
    def _create_default_rubric() -> Dict[EvaluationDimension, Dict]:
        """Create default evaluation rubric."""
        return {
            EvaluationDimension.CONTENT_QUALITY: {
                "weight": 0.20,
                "criteria": [
                    "Accuracy and correctness of information",
                    "Logical structure and organization",
                    "Clarity of main ideas",
                    "Supporting evidence and examples"
                ]
            },
            EvaluationDimension.DELIVERY_COMMUNICATION: {
                "weight": 0.20,
                "criteria": [
                    "Voice clarity and volume",
                    "Fluency and pacing",
                    "Confidence and authority",
                    "Appropriate language and terminology"
                ]
            },
            EvaluationDimension.VISUAL_ENGAGEMENT: {
                "weight": 0.15,
                "criteria": [
                    "Eye contact with audience",
                    "Natural gestures and posture",
                    "Movement and positioning",
                    "Overall physical presence"
                ]
            },
            EvaluationDimension.SLIDE_QUALITY: {
                "weight": 0.15,
                "criteria": [
                    "Readability and font sizes",
                    "Layout and visual hierarchy",
                    "Use of visuals and graphics",
                    "Consistency and professionalism"
                ]
            },
            EvaluationDimension.SPEECH_SLIDE_ALIGNMENT: {
                "weight": 0.15,
                "criteria": [
                    "Speech matches slide content",
                    "Smooth transitions between slides",
                    "No reading directly from slides",
                    "Effective use of visual aids"
                ]
            },
            EvaluationDimension.ORGANIZATION_TIME_MANAGEMENT: {
                "weight": 0.15,
                "criteria": [
                    "Introduction and conclusion quality",
                    "Time management and pacing",
                    "Logical flow between sections",
                    "Proper timing allocation"
                ]
            }
        }

    @abstractmethod
    def evaluate(
        self,
        video_path: str,
        slides_path: Optional[str] = None,
        student_name: str = "Student",
        rubric: Optional[Dict] = None
    ) -> EvaluationResult:
        """
        Evaluate a presentation.

        Args:
            video_path: Path to presentation video file
            slides_path: Path to slides (PDF or image)
            student_name: Name of the student
            rubric: Custom evaluation rubric (uses default if None)

        Returns:
            EvaluationResult with scores and feedback
        """
        pass

    def calculate_overall_score(self, dimensions: List[DimensionFeedback]) -> float:
        """Calculate weighted overall score from dimension scores."""
        rubric = self.default_rubric
        total_score = 0.0
        total_weight = 0.0

        for dim in dimensions:
            weight = rubric[dim.dimension]["weight"]
            total_score += dim.score * weight
            total_weight += weight

        return total_score / total_weight if total_weight > 0 else 0.0
