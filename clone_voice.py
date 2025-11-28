import os
import torch
from TTS.api import TTS
import sys

try:
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])
except ImportError:
    # Fallback or ignore if not needed/available
    pass
except AttributeError:
    # torch.serialization.add_safe_globals might not exist in older torch versions
    pass

def generate_cloned_speech(text, reference_audio_path, output_path="output.wav"):
    # Get device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    # elif torch.backends.mps.is_available():
    #     device = "mps"
    
    print(f"Using device: {device}")
    
    print("Loading XTTS model... (this may take a while on first run)")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    
    print("Generating speech...")
    tts.tts_to_file(text=text, speaker_wav=reference_audio_path, language="en", file_path=output_path)
    print(f"Speech generated and saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python clone_voice.py <reference_audio_path> <text_to_speak> [output_path]")
        print("Example: python clone_voice.py reference_audio.wav \"Hello, this is my cloned voice.\"")
        sys.exit(1)
        
    ref_audio = sys.argv[1]
    text = sys.argv[2]
    output = sys.argv[3] if len(sys.argv) > 3 else "output.wav"
    
    if not os.path.exists(ref_audio):
        print(f"Error: Reference audio file '{ref_audio}' not found.")
        sys.exit(1)
        
    try:
        generate_cloned_speech(text, ref_audio, output)
    except Exception as e:
        print(f"An error occurred: {e}")
