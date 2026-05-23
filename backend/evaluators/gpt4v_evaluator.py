"""
GPT-4V Vision Evaluator Implementation

Multimodal presentation evaluation using GPT-4V.
"""

import json
import logging
import base64
from typing import List, Dict, Optional
import cv2
import numpy as np
from openai import OpenAI

from .base_evaluator import (
    BaseEvaluator,
    EvaluationDimension,
    DimensionFeedback,
    CrossModalInsights,
    EvaluationResult
)


logger = logging.getLogger(__name__)


class GPT4VEvaluator(BaseEvaluator):
    """GPT-4V multimodal presentation evaluator."""
    
    def __init__(self, api_key: str, model: str = "gpt-4-vision-preview"):
        """Initialize GPT-4V evaluator."""
        super().__init__()
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def evaluate(
        self,
        video_path: str,
        slides_path: Optional[str] = None,
        student_name: str = "Student",
        rubric: Optional[Dict] = None
    ) -> EvaluationResult:
        """
        Evaluate presentation using GPT-4V.
        
        Args:
            video_path: Path to presentation video
            slides_path: Path to slides (optional)
            student_name: Student name
            rubric: Custom rubric (uses default if None)
        
        Returns:
            EvaluationResult with scores and feedback
        """
        from .video_processor import VideoProcessor
        from .slide_processor import SlideProcessor
        from .audio_processor import AudioProcessor
        
        try:
            logger.info(f"🎬 Starting evaluation for {student_name}")
            
            # Extract frames
            frames = VideoProcessor.extract_frames_uniform(video_path, num_frames=12)
            logger.info(f"✓ Extracted {len(frames)} frames")
            
            # Extract audio and transcribe
            audio_path = AudioProcessor.extract_audio_from_video(video_path)
            transcription = AudioProcessor.transcribe_audio(audio_path)
            logger.info(f"✓ Transcribed audio: {len(transcription['text'])} characters")
            
            # Extract slides if provided
            slides_text = ""
            if slides_path:
                try:
                    slides = SlideProcessor.extract_slides_from_pdf(slides_path)
                    slides_text = "\n\n".join(
                        SlideProcessor.extract_text_from_slide(slide) for slide in slides
                    )
                    logger.info(f"✓ Extracted {len(slides)} slides")
                except Exception as e:
                    logger.warning(f"Could not extract slides: {str(e)}")
            
            # Prepare image data for GPT-4V
            image_data = self._prepare_image_data(frames)
            
            # Get evaluation from GPT-4V
            evaluation_dict = self._call_gpt4v(
                image_data=image_data,
                transcription=transcription['text'],
                slides_text=slides_text,
                student_name=student_name
            )
            
            # Parse evaluation results
            dimensions = self._parse_dimension_feedback(evaluation_dict)
            cross_modal_insights = self._extract_cross_modal_insights(evaluation_dict)
            
            # Calculate overall score
            overall_score = self.calculate_overall_score(dimensions)
            
            # Extract recommendations
            recommendations = evaluation_dict.get("recommendations", [])
            
            result = EvaluationResult(
                student_name=student_name,
                overall_score=overall_score,
                dimensions=dimensions,
                cross_modal_insights=cross_modal_insights,
                recommendations=recommendations,
                model_provider="GPT-4V"
            )
            
            logger.info(f"✓ Evaluation complete. Overall score: {overall_score:.1f}/100")
            return result
        
        except Exception as e:
            logger.error(f"✗ Evaluation failed: {str(e)}")
            raise
    
    def _prepare_image_data(self, frames: List[np.ndarray]) -> List[Dict]:
        """Convert frames to base64 for API."""
        image_data = []
        
        for i, frame in enumerate(frames):
            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            b64_image = base64.b64encode(buffer).decode('utf-8')
            
            image_data.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64_image}"
                }
            })
        
        return image_data
    
    def _call_gpt4v(
        self,
        image_data: List[Dict],
        transcription: str,
        slides_text: str,
        student_name: str
    ) -> Dict:
        """Call GPT-4V API for evaluation."""
        
        # Build prompt
        prompt = self._build_evaluation_prompt(transcription, slides_text, student_name)
        
        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    *image_data,
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
        
        # Call API
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=2000,
            temperature=0.7
        )
        
        # Parse JSON response
        response_text = response.choices[0].message.content
        
        try:
            # Extract JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            json_str = response_text[json_start:json_end]
            evaluation_dict = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("Could not parse JSON from GPT-4V response")
            evaluation_dict = self._create_default_evaluation()
        
        return evaluation_dict
    
    def _build_evaluation_prompt(
        self,
        transcription: str,
        slides_text: str,
        student_name: str
    ) -> str:
        """Build evaluation prompt for GPT-4V."""
        
        return f"""
You are an expert presentation evaluator. Analyze the presentation images, transcription, and slide content to provide structured feedback.

TRANSCRIPTION:
{transcription[:1000]}...

SLIDE CONTENT:
{slides_text[:500]}...

Evaluate the presentation across these dimensions:
1. Content Quality - Accuracy, clarity, logical structure
2. Delivery & Communication - Voice clarity, fluency, confidence
3. Visual Engagement - Eye contact, gestures, posture
4. Slide Quality - Readability, layout, visual aids
5. Speech-Slide Alignment - Consistency between speech and slides
6. Organization & Time Management - Structure and pacing

Provide your evaluation as JSON with this exact structure:
{{
    "content_quality": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "delivery_communication": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "visual_engagement": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "slide_quality": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "speech_slide_alignment": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "organization_time_management": {{"score": <0-100>, "feedback": "...", "strengths": [...], "improvements": [...]}},
    "cross_modal_insights": {{
        "speech_slide_alignment": <0-1>,
        "engagement_score": <0-1>,
        "pacing_assessment": "<Excellent/Good/Needs Improvement>",
        "eye_contact_observed": <true/false>,
        "gesture_quality": "<Natural/Good/Needs Work>",
        "slide_clarity": "<Clear/Readable/Poor>",
        "speech_clarity": "<Clear/Acceptable/Unclear>"
    }},
    "recommendations": ["...", "..."]
}}
"""
    
    def _parse_dimension_feedback(self, evaluation_dict: Dict) -> List[DimensionFeedback]:
        """Parse dimension feedback from evaluation."""
        dimensions = []
        
        dimension_map = {
            "content_quality": EvaluationDimension.CONTENT_QUALITY,
            "delivery_communication": EvaluationDimension.DELIVERY_COMMUNICATION,
            "visual_engagement": EvaluationDimension.VISUAL_ENGAGEMENT,
            "slide_quality": EvaluationDimension.SLIDE_QUALITY,
            "speech_slide_alignment": EvaluationDimension.SPEECH_SLIDE_ALIGNMENT,
            "organization_time_management": EvaluationDimension.ORGANIZATION_TIME_MANAGEMENT
        }
        
        for key, dimension in dimension_map.items():
            if key in evaluation_dict:
                data = evaluation_dict[key]
                feedback = DimensionFeedback(
                    dimension=dimension,
                    score=float(data.get("score", 0)),
                    feedback=data.get("feedback", ""),
                    strengths=data.get("strengths", []),
                    improvements=data.get("improvements", []),
                    reasoning=data.get("feedback", "")
                )
                dimensions.append(feedback)
        
        return dimensions
    
    def _extract_cross_modal_insights(self, evaluation_dict: Dict) -> CrossModalInsights:
        """Extract cross-modal insights from evaluation."""
        cmi_data = evaluation_dict.get("cross_modal_insights", {})
        
        return CrossModalInsights(
            speech_slide_alignment=float(cmi_data.get("speech_slide_alignment", 0.5)),
            engagement_score=float(cmi_data.get("engagement_score", 0.5)),
            pacing_assessment=cmi_data.get("pacing_assessment", "Good"),
            eye_contact_observed=bool(cmi_data.get("eye_contact_observed", False)),
            gesture_quality=cmi_data.get("gesture_quality", "Good"),
            slide_clarity=cmi_data.get("slide_clarity", "Clear"),
            speech_clarity=cmi_data.get("speech_clarity", "Clear"),
            overall_coherence=float(cmi_data.get("speech_slide_alignment", 0.5))
        )
    
    def _create_default_evaluation(self) -> Dict:
        """Create default evaluation structure."""
        return {
            "content_quality": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "delivery_communication": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "visual_engagement": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "slide_quality": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "speech_slide_alignment": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "organization_time_management": {"score": 70, "feedback": "Assessment pending", "strengths": [], "improvements": []},
            "cross_modal_insights": {
                "speech_slide_alignment": 0.5,
                "engagement_score": 0.5,
                "pacing_assessment": "Unknown"
            },
            "recommendations": []
        }
