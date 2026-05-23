# 🎓 Students' Presentation Evaluator using Language-Vision Models

A comprehensive AI-powered system for automated evaluation of student presentations using multimodal analysis (video, audio, and slides). Designed to provide instructors with structured, explainable feedback rather than replacing human judgment.

## ✨ Features

### Core Capabilities
- **Multimodal Analysis**: Processes video, audio, and slide content simultaneously
- **Cross-Modal Reasoning**: Correlates speech with slides and body language
- **Structured Feedback**: Generates actionable insights across 6 evaluation dimensions
- **Rubric-Based Scoring**: Objective evaluation using predefined rubrics
- **Explainable AI**: Every score includes reasoning and specific recommendations

### Evaluation Dimensions

| Dimension | Focus Area |
|-----------|-----------|
| **Content Quality** | Accuracy, clarity, logical structure |
| **Delivery & Communication** | Voice clarity, fluency, confidence |
| **Visual Engagement** | Eye contact, gestures, posture |
| **Slide Quality** | Readiness, layout, visual aids |
| **Speech-Slide Alignment** | Consistency between speech and content |
| **Organization & Time Management** | Structure and pacing |

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────┐
│         Input Processing Pipeline            │
├─────────────────────────────────────────────┤
│  Video        Audio          Slides         │
│   │            │               │            │
│   └─ Frame  ─┘ └─ Transcribe ─┘ └─ OCR ──┐ │
│        Extraction    (Whisper)    Extraction│
└──────────────────────────────────────────────┘
                      │
            ┌─────────▼─────────┐
            │  LVM Integration  │
            │ (GPT-4V / Claude) │
            └─────────┬─────────┘
                      │
         ┌────────────▼────────────┐
         │  Cross-Modal Analysis   │
         │   • Speech-Slide Match  │
         │   • Engagement Patterns │
         │   • Pacing Analysis     │
         └────────────┬────────────┘
                      │
            ┌─────────▼─────────┐
            │ Structured Output │
            │  Scores + Feedback│
            │ Recommendations   │
            └───────────────────┘
```

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.9+
FFmpeg (for video processing)
API keys for LVM provider (OpenAI, Anthropic, etc.)
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/aprilmariae/presentation-evaluator-lvm.git
cd presentation-evaluator-lvm
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp backend/.env.example backend/.env
# Edit .env with your API keys
```

5. **Start the backend**
```bash
cd backend
python -m flask run
```

## 📡 API Endpoints

### Evaluate Presentation
**POST** `/api/v1/evaluate`

Request:
```json
{
  "video_path": "/path/to/presentation.mp4",
  "slides_path": "/path/to/slides.pdf",
  "student_name": "John Doe",
  "rubric": "default"
}
```

Response:
```json
{
  "student_name": "John Doe",
  "overall_score": 82.5,
  "dimensions": [
    {
      "name": "Content Quality",
      "score": 85,
      "feedback": "Well-structured presentation with clear main points...",
      "strengths": ["Logical flow", "Accurate information"],
      "improvements": ["Add more examples", "Cite sources"]
    }
  ],
  "cross_modal_insights": {
    "speech_slide_alignment": 0.88,
    "engagement_score": 0.79,
    "pacing_assessment": "Good"
  },
  "recommendations": [
    "Maintain consistent eye contact throughout",
    "Enhance transitions between slides"
  ]
}
```

## 🤖 Supported LVM Providers

### Proprietary Models (Recommended for Prototyping)
- **GPT-4V** - Best overall performance, highest cost
- **GPT-4 Turbo with Vision** - Balanced performance/cost
- **Claude 3 Vision** - Good for detailed reasoning

### Open-Source Alternatives (Research/Deployment)
- **LLaVA** - Lightweight, deployable locally
- **BLIP-2** - Strong vision-language capabilities
- **MiniGPT-4** - Resource-efficient option

## 📁 Project Structure

```
presentation-evaluator-lvm/
├── backend/
│   ├── evaluators/
│   │   ├── base_evaluator.py       # Abstract base class
│   │   ├── gpt4v_evaluator.py      # GPT-4V implementation
│   │   ├── claude_evaluator.py     # Claude implementation (coming soon)
│   │   └── llava_evaluator.py      # LLaVA implementation (coming soon)
│   ├── services/
│   │   ├── audio_processor.py      # Speech extraction & transcription
│   │   ├── video_processor.py      # Frame extraction & analysis
│   │   └── slide_processor.py      # OCR and text extraction
│   ├── app.py                      # Flask application
│   ├── config.py                   # Configuration management
│   └── requirements.txt            # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/             # React components
│   │   ├── pages/                  # Application pages
│   │   └── App.jsx
│   └── package.json
├── tests/
│   ├── test_evaluators.py
│   ├── test_services.py
│   └── test_api.py
├── docs/
│   ├── API.md                      # API documentation
│   ├── ARCHITECTURE.md             # System architecture
│   └── DEPLOYMENT.md               # Deployment guide
├── README.md                       # This file
├── LICENSE                         # MIT License
└── docker-compose.yml              # Docker configuration
```

## 🔧 Configuration

### Model Selection
Edit `backend/.env`:
```bash
MODEL_PROVIDER=gpt4v      # Options: gpt4v, claude, llava
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=...
```

### Evaluation Parameters
```python
# backend/config.py
MAX_FRAMES_PER_VIDEO = 12          # Key frames to extract
EVALUATION_TEMPERATURE = 0.7        # Model creativity (0-1)
MIN_SCORE_THRESHOLD = 30           # Failing threshold
```

## 📊 Output Format

Each evaluation produces:

1. **Individual Dimension Scores** (0-100)
   - Content Quality
   - Delivery & Communication
   - Visual Engagement
   - Slide Quality
   - Speech-Slide Alignment
   - Organization & Time Management

2. **Cross-Modal Insights**
   - Speech-slide alignment score
   - Engagement detection
   - Pacing analysis
   - Gesture/posture observations

3. **Actionable Recommendations**
   - Specific improvements for each dimension
   - Comparative strengths to build upon

## 🔒 Privacy & Ethics

- ✅ No personal data stored permanently
- ✅ Video uploads processed locally before LVM analysis
- ✅ Encrypted transmission to LVM providers
- ✅ Audit logs for compliance
- ✅ FERPA-compliant deployment options

## 🤝 Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Areas for Contribution
- [ ] Claude 3 Vision integration
- [ ] Open-source LVM support (LLaVA, BLIP-2)
- [ ] Frontend React dashboard
- [ ] Advanced pose/gaze detection
- [ ] Batch processing pipeline
- [ ] Mobile app

## 📚 Documentation

- [API Documentation](docs/API.md) - Detailed endpoint specs
- [Architecture Guide](docs/ARCHITECTURE.md) - System design deep-dive
- [Deployment Guide](docs/DEPLOYMENT.md) - Production setup
- [Contributing Guide](CONTRIBUTING.md) - How to contribute

## 📦 Dependencies

- `Flask` - Web framework
- `OpenAI` - GPT-4V API client
- `Anthropic` - Claude API client
- `opencv-python` - Video processing
- `librosa` - Audio analysis
- `openai-whisper` - Speech-to-text
- `pdf2image` - Slide extraction
- `pytesseract` - OCR
- `numpy`, `pandas` - Data processing

See `requirements.txt` for complete list.

## 🚢 Deployment

### Docker Deployment
```bash
docker-compose up -d
```

### Cloud Deployment
- AWS Lambda + ECS
- Google Cloud Run
- Azure Container Instances

See [Deployment Guide](docs/DEPLOYMENT.md) for details.

## 📈 Future Roadmap

- [ ] Real-time feedback during presentations
- [ ] Peer comparison analytics
- [ ] Longitudinal improvement tracking
- [ ] Mobile presentation delivery mode
- [ ] Integration with LMS (Canvas, Blackboard)
- [ ] Custom rubric builder UI
- [ ] Multi-language support

## 📝 License

MIT License - see [LICENSE](LICENSE) file for details

## 🙋 Support

- **Issues**: [GitHub Issues](https://github.com/aprilmariae/presentation-evaluator-lvm/issues)
- **Discussions**: [GitHub Discussions](https://github.com/aprilmariae/presentation-evaluator-lvm/discussions)
- **Email**: support@presentation-evaluator.dev

## 🎓 Citation

If you use this project in research, please cite:
```bibtex
@software{presentation_evaluator_2026,
  author = {aprilmariae},
  title = {Students' Presentation Evaluator using Language-Vision Models},
  year = {2026},
  url = {https://github.com/aprilmariae/presentation-evaluator-lvm}
}
```

---

**Note**: This project is designed as a decision-support tool for educators, not a replacement for human judgment. Instructors should always review AI-generated feedback and make final grading decisions.
