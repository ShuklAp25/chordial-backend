import numpy as np
import librosa
from scipy.ndimage import maximum_filter
import mmh3

def get_peaks(y, sr, n_fft=2048, hop_length=512, neighborhood=20, threshold_multiplier=2.0):
    """
    Find spectral peaks from the STFT (constellation map logic from notebook).
    """
    if len(y) == 0:
        return []
    
    # STFT magnitude
    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, center=False))
    
    # Local max filter
    local_max = maximum_filter(D, size=neighborhood)
    
    # Thresholding
    peaks_mask = (D == local_max) & (D > np.mean(D) * threshold_multiplier)
    
    # Convert mask to (freq, time)
    freq_idx, time_idx = np.where(peaks_mask)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)[freq_idx]
    times = librosa.frames_to_time(time_idx, sr=sr, hop_length=hop_length)
    
    # Sort chronologically
    order = np.argsort(times)
    return list(zip(times[order], freqs[order]))

def generate_fingerprints(peaks, fan_out=15, max_dt=2.0):
    """
    Generate Murmur3 hashes from peak pairs.
    """
    fingerprints = []
    for i, (t1, f1) in enumerate(peaks):
        for j in range(1, fan_out + 1):
            if i + j >= len(peaks):
                break
            
            t2, f2 = peaks[i + j]
            dt = t2 - t1
            
            if 0 < dt < max_dt:
                # Round to prevent float drift
                raw = f"{round(f1)}|{round(f2)}|{dt:.2f}"
                fp_hash = str(mmh3.hash(raw.encode())) # Use Murmur3 and convert to string
                fingerprints.append((fp_hash, t1))
                
    return fingerprints
