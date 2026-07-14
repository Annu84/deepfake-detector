import torch
import torch.nn as nn
import timm
import cv2
import librosa
import numpy as np
import gradio as gr
from torchvision import transforms
from PIL import Image
import tempfile
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============ LOAD VIDEO MODEL ============
video_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
video_model.load_state_dict(torch.load('models/deepfake_model_best_v2.pth', map_location=device))
video_model = video_model.to(device)
video_model.eval()

# ============ LOAD AUDIO MODEL ============
audio_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
audio_model.load_state_dict(torch.load('audio_model_augmented_best.pth', map_location=device))
audio_model = audio_model.to(device)
audio_model.eval()

# ============ TRANSFORMS ============
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============ FACE DETECTION (simple OpenCV, no facenet-pytorch needed) ============
# ============ FACE DETECTION (MTCNN, matching training exactly) ============
from facenet_pytorch import MTCNN

mtcnn = MTCNN(image_size=224, margin=20, device=device, post_process=False)

def extract_face_from_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        face_tensor = mtcnn(frame_rgb)
        if face_tensor is None:
            return None
        face_img = face_tensor.permute(1, 2, 0).cpu().numpy().astype('uint8')
        return Image.fromarray(face_img)
    except Exception:
        return None

def get_video_score(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_scores = []
    frame_count = 0
    while cap.isOpened() and frame_count < 30:  # check first 30 frames
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % 5 == 0:  # sample every 5th frame
            face_img = extract_face_from_frame(frame)
            if face_img is not None:
                input_tensor = image_transform(face_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = video_model(input_tensor)
                    prob = torch.softmax(output, dim=1)
                    fake_prob = prob[0][1].item()
                    frame_scores.append(fake_prob)
        frame_count += 1
    cap.release()

    if len(frame_scores) == 0:
        return None, "No face detected in video"
    avg_score = sum(frame_scores) / len(frame_scores)
    return avg_score, f"Analyzed {len(frame_scores)} frames"

import subprocess

def extract_audio_with_ffmpeg(video_path, output_wav_path):
    command = [
        'ffmpeg', '-y', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
        output_wav_path
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0

def get_audio_score(video_path):
    try:
        temp_wav = "temp_audio.wav"
        success = extract_audio_with_ffmpeg(video_path, temp_wav)

        if not success:
            return None, "ffmpeg audio extraction failed"

        audio, sr = librosa.load(temp_wav, sr=16000, duration=3.0)

        os.remove(temp_wav)

        target_len = int(3.0 * sr)
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))

        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, fmax=8000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_norm = ((mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min()) * 255).astype(np.uint8)

        img = Image.fromarray(mel_spec_norm).convert('RGB')
        input_tensor = image_transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = audio_model(input_tensor)
            prob = torch.softmax(output, dim=1)
            spoof_prob = prob[0][1].item()
        return spoof_prob, "Audio analyzed successfully (ffmpeg extraction)"
    except Exception as e:
        return None, f"Audio extraction failed: {str(e)}"

def analyze_video(video_path):
    if video_path is None:
        return "Please upload a video", "", ""

    video_score, video_msg = get_video_score(video_path)
    audio_score, audio_msg = get_audio_score(video_path)

    if video_score is None and audio_score is None:
        return "Could not analyze video (no face or audio detected)", video_msg, audio_msg

    if video_score is not None and audio_score is not None:
        final_score = 0.85 * video_score + 0.15 * audio_score
    elif video_score is not None:
        final_score = video_score
    else:
        final_score = audio_score

    verdict = "FAKE" if final_score > 0.5 else "REAL"
    confidence = final_score if verdict == "FAKE" else (1 - final_score)

    result = f"## Verdict: {verdict}\n**Confidence: {confidence*100:.1f}%**\n\n"
    result += f"- Video analysis: {video_score*100:.1f}% fake probability ({video_msg})\n" if video_score is not None else f"- Video analysis: N/A ({video_msg})\n"
    result += f"- Audio analysis: {audio_score*100:.1f}% spoof probability ({audio_msg}) — *note: audio detection is less reliable on compressed/real-world audio; treat as a secondary signal*\n" if audio_score is not None else f"- Audio analysis: N/A ({audio_msg})\n"

    return result, "", ""

# ============ GRADIO INTERFACE ============
demo = gr.Interface(
    fn=analyze_video,
    inputs=gr.Video(label="Upload a video to analyze"),
    outputs=[gr.Markdown(label="Result"), gr.Textbox(visible=False), gr.Textbox(visible=False)],
    title="Multi-Modal Deepfake Detector",
    description="Upload a video. This tool analyzes both the visual (face) and audio (voice) content to detect deepfakes and voice cloning.",
)

if __name__ == "__main__":
    demo.launch()