"""Завантаження датасету Google Speech Commands і перетворення аудіо у Mel-спектрограми."""
import hashlib
import os
import urllib.request
import zipfile

import torch
import torchaudio
from torch.utils.data import Dataset

DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
DEFAULT_CLASSES = ["yes", "no", "up", "down"]
SAMPLE_RATE = 16000
N_MELS = 40
N_FFT = 400
HOP_LENGTH = 160
GOLDEN_CANDIDATES = 10  # перші 10 файлів кожного класу — кандидати в еталонні зразки, у навчанні не беруть участі


def download(data_dir):
    """Завантажує і розпаковує датасет, якщо його ще немає."""
    root = os.path.join(data_dir, "mini_speech_commands")
    if os.path.isdir(root):
        return root
    os.makedirs(data_dir, exist_ok=True)
    archive = os.path.join(data_dir, "mini_speech_commands.zip")
    if not os.path.isfile(archive):
        print(f"[data] downloading {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, archive)
    print("[data] extracting archive")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    return root


def _bucket(name):
    """Детермінований поділ за хешем імені файлу: train / val / test."""
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def golden_files(data_dir, classes):
    """Кандидати в еталонні зразки: по GOLDEN_CANDIDATES файлів на клас, виключені з усіх вибірок."""
    root = download(data_dir)
    out = {}
    for label in classes:
        files = sorted(os.listdir(os.path.join(root, label)))
        out[label] = [os.path.join(root, label, f) for f in files[:GOLDEN_CANDIDATES]]
    return out


def file_list(data_dir, classes, split):
    root = download(data_dir)
    golden = {os.path.basename(p) for ps in golden_files(data_dir, classes).values() for p in ps}
    items = []
    for idx, label in enumerate(classes):
        for name in sorted(os.listdir(os.path.join(root, label))):
            if name in golden or not name.endswith(".wav"):
                continue
            if _bucket(label + "/" + name) == split:
                items.append((os.path.join(root, label, name), idx))
    return items


class MelSpectrogram:
    """Перетворює сирий сигнал у логарифмічну Mel-спектрограму фіксованого розміру."""

    def __init__(self):
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)

    def __call__(self, waveform):
        waveform = fit_length(waveform)
        mel = torch.log(self.transform(waveform) + 1e-6)
        return (mel - mel.mean()) / (mel.std() + 1e-6)


def fit_length(waveform, length=SAMPLE_RATE):
    """Обрізає або доповнює нулями сигнал до рівно 1 секунди."""
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    else:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[1] > length:
        waveform = waveform[:, :length]
    elif waveform.shape[1] < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[1]))
    return waveform


def load_wav(path_or_file):
    """Читає .wav і приводить його до 16 кГц моно."""
    waveform, sr = torchaudio.load(path_or_file)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)
    return waveform


class SpeechCommandsDataset(Dataset):
    def __init__(self, data_dir, classes, split):
        self.items = file_list(data_dir, classes, split)
        self.to_mel = MelSpectrogram()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.to_mel(load_wav(path)).squeeze(0), label
