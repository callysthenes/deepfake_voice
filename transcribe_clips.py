import os
import whisper
import csv
from tqdm import tqdm

def main():
    # Configuration
    model_name = "medium"  # 'base', 'small', 'medium', 'large'
    clips_dir = "/home/pv/deepfake/clips"
    output_file = "/home/pv/deepfake/metadata.csv"
    
    print(f"Loading Whisper model: {model_name}...")
    model = whisper.load_model(model_name)
    
    # Get all .wav files in clips directory
    wav_files = [f for f in os.listdir(clips_dir) if f.endswith(".wav")]
    wav_files.sort()
    
    if not wav_files:
        print("No .wav files found in clips directory.")
        return

    print(f"Found {len(wav_files)} clips. Starting transcription...")
    
    results = []
    
    for wav_file in tqdm(wav_files):
        file_path = os.path.join(clips_dir, wav_file)
        
        # Transcribe
        result = model.transcribe(file_path, language="es")
        text = result["text"].strip()
        
        # Format: filename|transcription
        results.append([wav_file, text])
    
    # Write to metadata.csv
    # LJSpeech format usually: metadata.csv
    print(f"Writing results to {output_file}...")
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|")
        for row in results:
            writer.writerow(row)
            
    print("Done!")

if __name__ == "__main__":
    main()
