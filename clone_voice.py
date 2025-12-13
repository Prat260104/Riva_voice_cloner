import os
import torch
from TTS.api import TTS
import sys
import argparse

try:
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])
except ImportError:
    pass
except AttributeError:
    pass

def generate_cloned_speech(text, reference_audio_path, output_path="output.wav", 
                           temperature=0.75, speed=1.0, repetition_penalty=5.0):
    # Get device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    # elif torch.backends.mps.is_available():
    #      device = "mps"
    
    print(f"Using device: {device}")
    
    print("Loading XTTS model... (this may take a while on first run)")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    
    print(f"Generating speech with:")
    print(f" - Text: {text}")
    print(f" - Reference: {reference_audio_path}")
    print(f" - Temp: {temperature}, Speed: {speed}, Rep. Penalty: {repetition_penalty}")

    tts.tts_to_file(
        text=text, 
        speaker_wav=reference_audio_path, 
        language="en", 
        file_path=output_path,
        temperature=temperature,
        speed=speed,
        repetition_penalty=repetition_penalty
    )
    print(f"Speech generated and saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clone voice using XTTS v2")
    parser.add_argument("reference_audio", help="Path to reference audio file (wav)")
    parser.add_argument("text", help="Text to speak")
    parser.add_argument("output_path", nargs="?", default="output.wav", help="Output WAV path")
    
    # Tuning arguments
    parser.add_argument("--temperature", type=float, default=0.75, help="Variance of generation (lower = more stable). Default 0.75")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed. Default 1.0")
    parser.add_argument("--repetition-penalty", type=float, default=5.0, help="Penalty for repetition. Default 5.0")

    args = parser.parse_args()

    if not os.path.exists(args.reference_audio):
        print(f"Error: Reference audio file '{args.reference_audio}' not found.")
        sys.exit(1)
        
    try:
        generate_cloned_speech(
            args.text, 
            args.reference_audio, 
            args.output_path,
            temperature=args.temperature,
            speed=args.speed,
            repetition_penalty=args.repetition_penalty
        )
    except Exception as e:
        print(f"An error occurred: {e}")
