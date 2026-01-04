import os
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import warnings
warnings.filterwarnings('ignore')

def check_and_fix_permissions():
    """Check and fix directory permissions"""
    try:
        # Test if we can write to current directory
        test_file = Path("test_write.permission")
        test_file.touch()
        test_file.unlink()
        return True
    except Exception as e:
        print(f"Permission error: {e}")
        # Try to create directories with explicit permissions
        try:
            os.makedirs("clips", mode=0o755, exist_ok=True)
            os.makedirs("processed", mode=0o755, exist_ok=True)
            return True
        except Exception as e2:
            print(f"Could not create directories: {e2}")
            return False

def validate_audio_file(audio_path):
    """Check if audio file is valid and get info"""
    try:
        info = sf.info(audio_path)
        print(f"Audio file info: {info}")
        return True, info
    except Exception as e:
        print(f"Error reading audio file: {e}")
        return False, None

def split_audio(input_path, output_dir="clips", clip_length=5, overlap=1):
    """
    Split audio file into clips of specified length with overlap
    
    Parameters:
    - input_path: Path to input audio file
    - output_dir: Directory to save clips
    - clip_length: Length of each clip in seconds
    - overlap: Overlap between clips in seconds
    """
    
    # Check permissions
    if not check_and_fix_permissions():
        print("ERROR: Cannot write to directory. Check permissions.")
        return False
    
    # Validate input file
    is_valid, audio_info = validate_audio_file(input_path)
    if not is_valid:
        print("ERROR: Invalid audio file.")
        return False
    
    try:
        # Load audio with librosa (more robust)
        print(f"Loading audio: {input_path}")
        y, sr = librosa.load(input_path, sr=None, mono=True)
        
        print(f"Audio loaded: {len(y)} samples, {sr} Hz")
        print(f"Duration: {len(y)/sr:.2f} seconds")
        
        # Calculate samples per clip and overlap
        samples_per_clip = int(clip_length * sr)
        samples_overlap = int(overlap * sr)
        step = samples_per_clip - samples_overlap
        
        if step <= 0:
            print("ERROR: Overlap must be less than clip length.")
            return False
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, mode=0o755)
        
        num_clips = max(1, (len(y) - samples_overlap) // step)
        print(f"Will create {num_clips} clips")
        
        successful_clips = 0
        
        for i in range(num_clips):
            start_sample = i * step
            end_sample = min(start_sample + samples_per_clip, len(y))
            
            # Ensure we have enough samples
            if end_sample - start_sample < sr:  # Less than 1 second
                print(f"Clip {i} too short, skipping...")
                continue
            
            clip = y[start_sample:end_sample]
            
            # Normalize audio to prevent clipping
            if np.max(np.abs(clip)) > 0:
                clip = clip / np.max(np.abs(clip)) * 0.95
            
            # Save clip
            output_file = output_path / f"clip_{i:04d}.wav"
            
            try:
                # Use soundfile with explicit subtype
                sf.write(
                    str(output_file),
                    clip,
                    sr,
                    subtype='PCM_16'  # Explicitly specify 16-bit PCM
                )
                print(f"Saved: {output_file} ({len(clip)/sr:.2f}s)")
                successful_clips += 1
                
            except Exception as e:
                print(f"Error saving clip {i}: {e}")
                # Try alternative: use scipy or wave module
                try:
                    from scipy.io import wavfile
                    wavfile.write(str(output_file), sr, (clip * 32767).astype(np.int16))
                    print(f"Saved with scipy: {output_file}")
                    successful_clips += 1
                except Exception as e2:
                    print(f"Alternative save also failed: {e2}")
        
        print(f"\nSuccessfully created {successful_clips} clips.")
        return successful_clips > 0
        
    except Exception as e:
        print(f"ERROR during processing: {e}")
        import traceback
        traceback.print_exc()
        return False

def process_podcast_audio(input_file, clean_first=True):
    """Process podcast audio with optional cleaning"""
    
    if clean_first:
        print("Cleaning audio first...")
        cleaned_file = "processed/cleaned.wav"
        clean_audio(input_file, cleaned_file)
        input_file = cleaned_file
    
    # Split into clips
    success = split_audio(
        input_file,
        output_dir="clips",
        clip_length=5,  # 5-second clips
        overlap=0.5     # 0.5 second overlap
    )
    
    if success:
        print("\nClips are ready in 'clips/' directory.")
        # Create a manifest file
        create_manifest()
    else:
        print("\nFailed to create clips.")

def clean_audio(input_path, output_path):
    """Clean audio by removing noise and normalizing"""
    try:
        import noisereduce as nr
        
        print(f"Cleaning: {input_path}")
        y, sr = librosa.load(input_path, sr=16000, mono=True)
        
        # Apply noise reduction
        print("Applying noise reduction...")
        y_clean = nr.reduce_noise(y=y, sr=sr, stationary=False)
        
        # Normalize
        y_clean = y_clean / np.max(np.abs(y_clean)) * 0.9
        
        # Save cleaned audio
        sf.write(output_path, y_clean, sr, subtype='PCM_16')
        print(f"Saved cleaned audio: {output_path}")
        
    except Exception as e:
        print(f"Could not clean audio: {e}")
        # If cleaning fails, just copy the original
        import shutil
        shutil.copy(input_path, output_path)
        print(f"Copied original to: {output_path}")

def create_manifest():
    """Create a manifest file for all clips"""
    clips_dir = Path("clips")
    if not clips_dir.exists():
        print("No clips directory found.")
        return
    
    manifest = []
    for clip_file in sorted(clips_dir.glob("*.wav")):
        try:
            info = sf.info(str(clip_file))
            manifest.append({
                "file": clip_file.name,
                "duration": info.duration,
                "samplerate": info.samplerate,
                "channels": info.channels
            })
        except:
            continue
    
    if manifest:
        import json
        with open("clips/manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"Created manifest with {len(manifest)} clips.")

def main():
    """Main function with command line support"""
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        # Look for audio files in current directory
        audio_files = list(Path(".").glob("*.wav")) + \
                     list(Path(".").glob("*.mp3")) + \
                     list(Path(".").glob("*.m4a"))
        
        if not audio_files:
            print("No audio files found. Please specify a file.")
            return
        
        input_file = str(audio_files[0])
        print(f"Using first audio file found: {input_file}")
    
    # Check if file exists
    if not Path(input_file).exists():
        print(f"File not found: {input_file}")
        return
    
    # Process the audio
    process_podcast_audio(input_file, clean_first=True)

if __name__ == "__main__":
    main()
