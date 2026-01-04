# Deepfake Voice Cloning Workshop

This repository contains an educational workflow for creating a custom AI voice clone using **Coqui XTTS v2**.

## Project Overview

The goal of this project is to demonstrate the end-to-end process of training a Text-to-Speech (TTS) model on a custom voice. We use a YouTube video as the source, process it into a dataset, and fine-tune a pre-trained GPT-based model.

### Key Features
- **Download**: Extract clean audio from YouTube.
- **Process**: Automated splitting and normalization of audio.
- **Transcribe**: Auto-labeling of audio using OpenAI Whisper.
- **Train**: Fine-tuning XTTS v2 (~20 epochs).
- **Inference**: Generating new speech in Spanish (or other languages).

## Contents

- `xtts_edu_workflow.ipynb`: **Start Here!** The complete step-by-step Jupyter Notebook.
- `train_xtts.py`: Standalone Python script for training (if not using the notebook).
- `infer_xtts.py`: Standalone script for running inference.
- `convert_mp3_wav.py`, `split_clips.py`, `transcribe_clips.py`: Helper utilities.
- `output_socialism.wav`: An example of the generated voice output.

## Installation

1. Clone this repository.
2. Install Python 3.9+ and CUDA (if using GPU).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   sudo apt-get install ffmpeg
   ```

## Usage

Open `xtts_edu_workflow.ipynb` in Jupyter Lab, VS Code, or Google Colab and follow the instructions in the cells.

## Credits

- Powered by [Coqui TTS](https://github.com/coqui-ai/TTS)
- Uses [OpenAI Whisper](https://github.com/openai/whisper)
