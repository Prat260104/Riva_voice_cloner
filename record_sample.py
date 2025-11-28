import sounddevice as sd
import soundfile as sf
import numpy as np
import sys

def record_audio(duration=10, fs=44100, filename="reference_audio.wav"):
    print(f"Recording for {duration} seconds...")
    print("Speak clearly into the microphone.")
    
    # Record audio
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()  # Wait until recording is finished
    
    print("Recording finished.")
    
    # Save as WAV file
    sf.write(filename, recording, fs)
    print(f"Saved to {filename}")

if __name__ == "__main__":
    try:
        duration = 10
        if len(sys.argv) > 1:
            try:
                duration = int(sys.argv[1])
            except ValueError:
                print("Usage: python record_sample.py [duration_in_seconds]")
                sys.exit(1)
        
        input(f"Press Enter to start recording for {duration} seconds (or Ctrl+C to cancel)...")
        record_audio(duration=duration)
        
    except KeyboardInterrupt:
        print("\nRecording cancelled.")
    except Exception as e:
        print(f"An error occurred: {e}")
