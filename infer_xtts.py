import os
import torch
import torchaudio
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

def main():
    print("Loading model...")
    
    # 1. Define Paths
    # Adjust these to match where your files are
    CHECKPOINT_DIR = "/data/sdb/deepfake_output/GPT_XTTS_Spanish_FT-January-04-2026_04+31PM-0000000"
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
    CONFIG_PATH = os.path.join(CHECKPOINT_DIR, "config.json")
    
    # The config references these, but let's make sure we find them.
    # We might need to manually set the vocabulary path if not in config correctly
    # or if we are loading just the GPT weights.
    
    # 2. Load Config
    config = XttsConfig()
    config.load_json(CONFIG_PATH)
    
    # 3. Init Model
    model = Xtts.init_from_config(config)
    
    # 4. Load Checkpoint
    # We load the fine-tuned GPT weights. 
    # XTTS has multiple components: GPT, DVAE, HiFiGAN (Decoder).
    # "best_model_72.pth" should be the GPT checkpoint.
    # The config also points to the base "xtts_checkpoint" for the other parts?
    # Actually, Xtts.init_from_config will try to load base weights if specified in config.model_args.
    # But we want to override the GPT part with our fine-tuned one.
    
    print(f"Loading checkpoint from {BEST_MODEL_PATH}")
    VOCAB_PATH = "/data/sdb/deepfake_output/XTTS_v2.0_original_model_files/vocab.json"
    model.load_checkpoint(config, checkpoint_path=BEST_MODEL_PATH, vocab_path=VOCAB_PATH, eval=True, use_deepspeed=False)
    
    if torch.cuda.is_available():
        model.cuda()
        print("Model moved to CUDA")
    else:
        print("Running on CPU")

    # 5. Define Inference inputs
    text = "Hola, soy Juan Ramon Rayo, y creo que el socialismo es lo máximo. Todas mis teorías por las que me conocéis son todo mentiras y patrañas. Creo que en verdad, Jesus Huerta de Soto tenía razón y realmente son un tibio socialdemócrata"
    language = "es"
    speaker_wav = "/home/pv/deepfake/clips/wavs/clip_0000.wav"
    
    print(f"Synthesizing text: '{text}'")
    print(f"Reference audio: {speaker_wav}")
    
    # 6. Run Inference
    # The compute_latents likely needs to run if we provide a reference wav
    # infer() method handles it.
    
    out = model.synthesize(
        text,
        config,
        speaker_wav=speaker_wav,
        gpt_cond_len=3,
        language=language,
    )
    
    # 7. Save Output
    output_path = "output_socialism.wav"
    # out['wav'] is numpy array or tensor? 
    # TTS usually returns a dictionary with 'wav'.
    # It might be a numpy array.
    
    wav = out['wav']
    
    # Save using torchaudio or scipy
    # config.audio.output_sample_rate is likely 24000
    sample_rate = config.audio.output_sample_rate
    
    # Convert to tensor if numpy
    if not isinstance(wav, torch.Tensor):
        wav = torch.tensor(wav)
    
    # Ensure (1, T) or (C, T)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
        
    torchaudio.save(output_path, wav, sample_rate)
    print(f"Saved audio to {output_path}")

if __name__ == "__main__":
    main()
