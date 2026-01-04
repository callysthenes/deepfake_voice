from pydub import AudioSegment
import os

def mp3_to_wav(mp3_path, wav_path, sample_rate=22050):
    audio = AudioSegment.from_mp3(mp3_path)
    audio = audio.set_frame_rate(sample_rate).set_channels(1)
    audio.export(wav_path, format="wav")

# Example usage
mp3_folder = "/home/pv/deepfake"
wav_folder = "/home/pv/deepfake"
for file in os.listdir(mp3_folder):
    if file.endswith(".mp3"):
        mp3_path = os.path.join(mp3_folder, file)
        wav_path = os.path.join(wav_folder, file.replace(".mp3", ".wav"))
        mp3_to_wav(mp3_path, wav_path)
