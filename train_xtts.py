
import os
import torch

# Monkeypatch torch.load to default weights_only=False
_original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = safe_load

from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig, XttsAudioConfig
from TTS.utils.manage import ModelManager

def main():
    # 1. Define Paths
    RUN_NAME = "GPT_XTTS_Spanish_FT"
    PROJECT_NAME = "XTTS_Train"
    OUT_PATH = "/data/sdb/deepfake_output"
    DATA_PATH = "/home/pv/deepfake"
    METADATA_FILE = "metadata.csv"
    
    os.makedirs(OUT_PATH, exist_ok=True)
    
    # 2. Dataset Config
    config_dataset = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name="my_dataset",
        path=os.path.join(DATA_PATH, "clips"),
        meta_file_train=os.path.join(DATA_PATH, METADATA_FILE),
        language="es",
    )
    DATASETS_CONFIG_LIST = [config_dataset]
    
    # 3. Model & Assets Paths
    # We will use the existing model dir we found earlier if possible, or let it download.
    # The default location was: /home/pv/.local/share/tts/tts_models--multilingual--multi-dataset--xtts_v2
    # But GPTTrainer usually expects components.
    
    CHECKPOINTS_OUT_PATH = os.path.join(OUT_PATH, "XTTS_v2.0_original_model_files")
    os.makedirs(CHECKPOINTS_OUT_PATH, exist_ok=True)
    
    DVAE_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/dvae.pth"
    MEL_NORM_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/mel_stats.pth"
    TOKENIZER_FILE_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json"
    XTTS_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/model.pth"

    DVAE_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(DVAE_CHECKPOINT_LINK))
    MEL_NORM_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(MEL_NORM_LINK))
    TOKENIZER_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(TOKENIZER_FILE_LINK))
    XTTS_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(XTTS_CHECKPOINT_LINK))

    # Download if needed
    files_to_download = []
    if not os.path.isfile(DVAE_CHECKPOINT): files_to_download.append(DVAE_CHECKPOINT_LINK)
    if not os.path.isfile(MEL_NORM_FILE): files_to_download.append(MEL_NORM_LINK)
    if not os.path.isfile(TOKENIZER_FILE): files_to_download.append(TOKENIZER_FILE_LINK)
    if not os.path.isfile(XTTS_CHECKPOINT): files_to_download.append(XTTS_CHECKPOINT_LINK)
    
    if files_to_download:
        print(" > Downloading missing XTTS support files...")
        ModelManager._download_model_files(files_to_download, CHECKPOINTS_OUT_PATH, progress_bar=True)
        
    # 4. Trainer Config
    model_args = GPTArgs(
        max_conditioning_length=132300,
        min_conditioning_length=66150,
        debug_loading_failures=True,
        max_wav_length=255995,
        max_text_length=200,
        mel_norm_file=MEL_NORM_FILE,
        dvae_checkpoint=DVAE_CHECKPOINT,
        xtts_checkpoint=XTTS_CHECKPOINT,
        tokenizer_file=TOKENIZER_FILE,
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    
    audio_config = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    
    config = GPTTrainerConfig(
        output_path=OUT_PATH,
        model_args=model_args,
        run_name=RUN_NAME,
        project_name=PROJECT_NAME,
        audio=audio_config,
        batch_size=2,
        batch_group_size=48,
        epochs=20,
        eval_batch_size=2,
        num_loader_workers=4,
        eval_split_max_size=256,
        print_step=10, # frequent print
        log_model_step=72,
        save_step=72,
        save_n_checkpoints=2,
        save_checkpoints=True,
        print_eval=False,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=5e-06,
        lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [50000, 150000, 300000], "gamma": 0.5, "last_epoch": -1},
    )
    
    # 5. Initialize
    print("Initializing GPT Model...")
    model = GPTTrainer.init_from_config(config)
    
    print("Loading samples...")
    train_samples, eval_samples = load_tts_samples(
        DATASETS_CONFIG_LIST,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    
    print("Starting Trainer...")
    trainer = Trainer(
        TrainerArgs(
            restore_path=None,
            skip_train_epoch=False,
            start_with_eval=False,
        ),
        config,
        output_path=OUT_PATH,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    
    print("Start Fitting...")
    trainer.fit()

if __name__ == "__main__":
    main()
