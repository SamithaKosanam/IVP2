import os
import glob
import numpy as np
import nibabel as nib
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# ======================================================
# Paths
# ======================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(ROOT_DIR, "stimuli")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======================================================
# Parameters
# ======================================================
TR = 1.5
N_FFT = 512
HOP_LENGTH = 256
RIDGE_ALPHA = 100.0
N_MELS = 40
SR_TARGET = 22050

# ======================================================
# Helpers
# ======================================================
def is_gzipped(path):
    with open(path, 'rb') as f:
        return f.read(2) == b'\x1f\x8b'

def load_fmri_4d(path):
    if path.endswith(".nii.gz") and not is_gzipped(path):
        path = path.replace(".nii.gz", ".nii")
    nii = nib.load(path)
    return nii.get_fdata()  # (x,y,z,t)

def extract_task_name(path):
    base = os.path.basename(path)
    return base.split("task-")[1].split("_bold")[0].lower()

def extract_subject(path):
    return os.path.basename(os.path.dirname(os.path.dirname(path)))

def extract_session(path):
    return os.path.basename(os.path.dirname(path))

def audio_to_mel(audio_path):
    y, sr = sf.read(audio_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR_TARGET:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_TARGET)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR_TARGET, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    return np.log1p(mel)

def align_audio_to_fmri(fmri_ts, mel):
    T = fmri_ts.shape[0]
    mel_T = mel.shape[1]
    aligned = np.zeros((T, mel.shape[0]))
    x_old = np.linspace(0, 1, mel_T)
    x_new = np.linspace(0, 1, T)
    for m in range(mel.shape[0]):
        aligned[:, m] = np.interp(x_new, x_old, mel[m])
    return aligned

# ======================================================
# Locate dataset
# ======================================================
subjects = ["sub-UTS01", "sub-UTS02"]
sessions = ["ses-1", "ses-2"]

fmri_files = []
for sub in subjects:
    for ses in sessions:
        fmri_files.extend(
            glob.glob(os.path.join(ROOT_DIR, sub, ses, "func", "*_bold.nii.gz"))
        )

fmri_files = sorted(fmri_files)
audio_files = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))

print(f"Found {len(fmri_files)} fMRI runs")
print(f"Found {len(audio_files)} audio files")

# ======================================================
# Global voxel mask
# ======================================================
print("Computing global voxel mask...")
all_runs = []
for f in fmri_files:
    d = load_fmri_4d(f)
    all_runs.append(d.reshape(-1, d.shape[-1]).T)

all_concat = np.concatenate(all_runs, axis=0)
global_mask = np.std(all_concat, axis=0) > 1e-6
print(f"Global voxel count: {global_mask.sum()}")

# ======================================================
# Map audio filenames
# ======================================================
audio_map = {os.path.splitext(os.path.basename(a))[0].lower(): a for a in audio_files}

# ======================================================
# Run-wise reconstruction
# ======================================================
for fpath in fmri_files:
    task = extract_task_name(fpath)
    if task not in audio_map:
        continue

    sub = extract_subject(fpath)
    ses = extract_session(fpath)

    print(f"Processing {sub}, {ses}, task={task}")

    # Load fMRI and audio
    fmri_4d = load_fmri_4d(fpath)
    fmri_ts = fmri_4d.reshape(-1, fmri_4d.shape[-1]).T[:, global_mask]

    mel = audio_to_mel(audio_map[task])
    mel_aligned = align_audio_to_fmri(fmri_ts, mel)

    # Normalize
    X_scaler = StandardScaler()
    Y_scaler = StandardScaler()
    X_scaled = X_scaler.fit_transform(fmri_ts)
    Y_scaled = Y_scaler.fit_transform(mel_aligned)

    # Train Ridge regression (leave-one-run-out style)
    ridge = Ridge(alpha=RIDGE_ALPHA)
    ridge.fit(X_scaled, Y_scaled)  # Here, we can optionally train on other runs

    # Predict (same run here for demonstration)
    Y_pred_scaled = ridge.predict(X_scaled)
    Y_pred = Y_scaler.inverse_transform(Y_pred_scaled)

    # Reconstruct audio
    mel_pred = np.expm1(Y_pred.T)
    audio_rec = librosa.feature.inverse.mel_to_audio(
        mel_pred, sr=SR_TARGET, n_fft=N_FFT, hop_length=HOP_LENGTH, n_iter=32
    )

    # Save reconstructed audio
    out_audio = os.path.join(OUTPUT_DIR, f"reconstructed_{sub}_{ses}_{task}.wav")
    sf.write(out_audio, audio_rec, SR_TARGET)
    print(f"Saved audio → {out_audio}")

    # Save spectrogram comparison
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    librosa.display.specshow(mel[:, :200], sr=SR_TARGET, hop_length=HOP_LENGTH)
    plt.title("Original Mel Spectrogram")
    plt.subplot(1, 2, 2)
    librosa.display.specshow(mel_pred[:, :200], sr=SR_TARGET, hop_length=HOP_LENGTH)
    plt.title("Reconstructed Mel Spectrogram")
    plt.tight_layout()
    out_fig = os.path.join(OUTPUT_DIR, f"spectrogram_{sub}_{ses}_{task}.png")
    plt.savefig(out_fig)
    plt.close()
    print(f"Saved spectrogram → {out_fig}")
