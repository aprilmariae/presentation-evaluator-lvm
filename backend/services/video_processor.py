"""
Video Processing Module

Handles video frame extraction, metadata retrieval, and visual analysis.
"""

import cv2
import logging
from typing import List, Dict, Tuple
import numpy as np


logger = logging.getLogger(__name__)


class VideoProcessor:
    """Process video files for presentation evaluation."""
    
    @staticmethod
    def get_metadata(video_path: str) -> Dict:
        """
        Extract metadata from video file.
        
        Returns:
            Dictionary with video metadata (duration, fps, resolution, etc.)
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            duration_seconds = total_frames / fps if fps > 0 else 0
            
            cap.release()
            
            return {
                "fps": fps,
                "total_frames": total_frames,
                "duration_seconds": round(duration_seconds, 2),
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}"
            }
        
        except Exception as e:
            logger.error(f"Error extracting video metadata: {str(e)}")
            raise
    
    @staticmethod
    def extract_frames_uniform(
        video_path: str,
        num_frames: int = 12
    ) -> List[np.ndarray]:
        """
        Extract uniformly distributed frames from video.
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract
        
        Returns:
            List of extracted frames as numpy arrays
        """
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            frame_indices = VideoProcessor._get_frame_indices(total_frames, num_frames)
            frames = []
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                
                if ret:
                    frames.append(frame)
            
            cap.release()
            logger.info(f"✓ Extracted {len(frames)} frames from video")
            return frames
        
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            raise
    
    @staticmethod
    def extract_keyframes(
        video_path: str,
        num_frames: int = 12,
        threshold: float = 25.0
    ) -> List[np.ndarray]:
        """
        Extract keyframes based on scene detection.
        
        Args:
            video_path: Path to video file
            num_frames: Approximate number of frames to extract
            threshold: Scene change detection threshold
        
        Returns:
            List of keyframe arrays
        """
        try:
            cap = cv2.VideoCapture(video_path)
            keyframes = []
            prev_frame = None
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if prev_frame is None:
                    keyframes.append(frame)
                else:
                    # Compute frame difference
                    diff = cv2.absdiff(
                        cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    )
                    mean_diff = np.mean(diff)
                    
                    if mean_diff > threshold:
                        keyframes.append(frame)
                
                prev_frame = frame
                frame_count += 1
                
                if len(keyframes) >= num_frames:
                    break
            
            cap.release()
            logger.info(f"✓ Extracted {len(keyframes)} keyframes")
            return keyframes
        
        except Exception as e:
            logger.error(f"Error extracting keyframes: {str(e)}")
            raise
    
    @staticmethod
    def _get_frame_indices(total_frames: int, num_frames: int) -> List[int]:
        """Get evenly distributed frame indices."""
        if total_frames <= num_frames:
            return list(range(total_frames))
        
        step = total_frames / num_frames
        return [int(i * step) for i in range(num_frames)]
    
    @staticmethod
    def detect_motion(frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        Detect motion between two frames.
        
        Returns:
            Motion score (0.0 - 1.0)
        """
        try:
            # Convert to grayscale
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            
            # Compute optical flow
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            
            # Calculate motion magnitude
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            motion_score = np.mean(mag) / 255.0
            
            return min(1.0, motion_score)
        
        except Exception as e:
            logger.warning(f"Motion detection failed: {str(e)}")
            return 0.0
    
    @staticmethod
    def analyze_brightness(frames: List[np.ndarray]) -> Dict:
        """
        Analyze brightness levels across frames.
        
        Returns:
            Dictionary with brightness statistics
        """
        brightness_values = []
        
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            brightness_values.append(brightness)
        
        return {
            "mean_brightness": float(np.mean(brightness_values)),
            "min_brightness": float(np.min(brightness_values)),
            "max_brightness": float(np.max(brightness_values)),
            "std_brightness": float(np.std(brightness_values))
        }
