# \# Multi-Modal Deepfake Detector

# 

# An AI-powered security tool that detects deepfakes by analyzing \*\*both\*\* the visual (face) and audio (voice) content of a video, combining both signals into one explainable verdict.

# 

# \## Motivation

# 

# Deepfakes are an increasingly used vector for fraud, scams, and disinformation — from voice-cloned phone scams to face-swapped fake video calls. This project explores building a practical, multi-modal detection system rather than relying on a single signal.







# \## Demo

# 

# !\[Demo](examples/demo.gif)





# \## Architecture

# 

# \- \*\*Video branch\*\*: Extracts faces from video frames (MTCNN) → classifies real/fake using a fine-tuned EfficientNet-B0 (transfer learning)

# \- \*\*Audio branch\*\*: Converts audio to mel-spectrograms → classifies real/spoofed voice using a second fine-tuned EfficientNet-B0

# \- \*\*Fusion\*\*: Weighted combination of both scores into a final verdict, with a full breakdown shown to the user

# \- \*\*Explainability\*\*: Grad-CAM heatmaps show which facial regions drove the video model's decision

# 

# \## Results

# 

# | Branch | Dataset | Validation Accuracy |

# |---|---|---|

# | Video | DFDC (Deepfake Detection Challenge) | 85-88% |

# | Audio | ASVspoof 2019 (LA) | 98.5% (99.16% with augmentation) |

# 

# \### Grad-CAM Examples

# 

# See `/examples` folder — heatmaps show the model consistently focuses on the central facial region (nose, mouth, eyes) for fake classifications, consistent with where deepfake blending artifacts typically occur.

# 

# \## Key Finding: Real-World Generalization Gap

# 

# Rigorous testing on real-world video data (beyond the training benchmark) revealed an important limitation: while the audio model achieves 98.5%+ accuracy on ASVspoof's own benchmark, it does not generalize well to audio extracted from real-world compressed video (AAC codec), consistently over-flagging genuine audio as "spoofed."

# 

# \*\*Two fix attempts were made:\*\*

# 1\. Generic noise/gain augmentation during training — improved benchmark accuracy (99.16%) but did not fix real-world performance

# 2\. Simulated AAC/MP3 codec compression during training — also did not resolve the gap

# 

# This suggests the domain gap is more fundamental than surface-level audio distortion, likely requiring a more diverse training dataset (e.g., ASVspoof's "in-the-wild" subsets) to fully resolve — noted here as future work.

# 

# \*\*As a result\*\*, the fusion logic weights the video branch more heavily (85/15 split), since it was validated to generalize correctly on fresh test data, while the audio score is still shown transparently as a secondary signal.

# 

# \## Tech Stack

# 

# Python, PyTorch, timm (EfficientNet-B0), OpenCV, facenet-pytorch (MTCNN), librosa, Gradio

# 

# \## Running Locally

# 

# ```bash

# pip install -r requirements.txt

# python app.py

# ```

# 

# Then open `http://127.0.0.1:7860` in your browser.

# 

# \## Project Structure

# 

# ```

# ├── app.py                          # Gradio fusion app

# ├── requirements.txt

# ├── models/

# │   ├── deepfake\_model\_best\_v2.pth  # Video branch checkpoint

# │   └── audio\_model\_augmented\_best.pth  # Audio branch checkpoint

# └── examples/                       # Grad-CAM visualization examples

# ```

