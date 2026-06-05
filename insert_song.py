import sys
import os
import requests
import librosa
from mutagen.mp3 import MP3
from mutagen.id3 import ID3
from chordial_fingerprinting.fingerprinting import get_peaks, generate_fingerprints

# API Configuration
BASE_URL = "https://chordial-api.mike-r-karras.workers.dev"
ADMIN_TOKEN = "9a1f7c3e5b8d2a4f6c0e1b3d5f7a9c2e4b6d8f0a1c3e5f7b9d2a4c6e8f1b3d"
API_TOKEN = "5d3c8f8b6b9f4f0e9f8f3d8c7a1b2e4f6c9d0a8b7e3f1c2d4a5b6c7d8e9f0a1"
#file_path = './No Scrubs.mp3'

def get_metadata(file_path):
    """
    Extract metadata and duration from an MP3 file.
    """
    try:
        audio = MP3(file_path, ID3=ID3)
        tags = audio.tags or {}
        
        # ID3 mapping
        name = tags.get('TIT2').text[0] if tags.get('TIT2') else None
        artist = tags.get('TPE1').text[0] if tags.get('TPE1') else None
        album = tags.get('TALB').text[0] if tags.get('TALB') else None
        
        year = None
        if tags.get('TDRC'):
            year = str(tags.get('TDRC').text[0])
        elif tags.get('TYER'):
            year = str(tags.get('TYER').text[0])
            
        return {
            "name": name,
            "artist": artist,
            "album": album,
            "year": year,
            "duration": audio.info.length
        }
    except Exception as e:
        print(f"Error reading metadata: {e}")
        return {"name": None, "artist": None, "album": None, "year": None, "duration": 0}

def select_or_insert_song(metadata, file_path):
    """
    Search for an extant song entry or insert a new one if not found.
    Returns the song_id.
    """
    url = f"{BASE_URL}/songs"
    headers = {"Authorization": f"Bearer {API_TOKEN}", "Content-Type": "application/json"}
    
    name = metadata.get("name") or "Unknown Name"
    artist = metadata.get("artist") or "Unknown Artist"
    album = metadata.get("album") or "Unknown Album"
    year = int(metadata.get("year")) if metadata.get("year") and str(metadata.get("year")).isdigit() else 1900
    
    # First, try to find an existing song
    params = {"name": name, "artist": artist, "album": album, "year": year}
    try:
        get_res = requests.get(url, params=params, headers=headers)
        if get_res.status_code == 200:
            data = get_res.json()
            # The API might return the list in 'result' or directly
            songs = data['songs'][0]
            if isinstance(songs, list) and len(songs) > 0:
                return songs[0].get("id")
            elif isinstance(songs, dict) and songs.get("id"):
                return songs.get("id")
    except Exception as e:
        print(f"API Song Search Error: {e}")

    # If not found, insert the song
    body = {
        "name": name,
        "artist": artist,
        "album": album,
        "year": year,
        "duration": metadata.get("duration", 0),
        "sample_rate": 22050,
        "file_path": os.path.abspath(file_path)
    }
    
    try:
        headers = {"Authorization": f"Bearer {ADMIN_TOKEN}", "Content-Type": "application/json"}
        response = requests.post(url, json=body, headers=headers)
        if response.status_code == 201:
            data = response.json()
            song = data.get('song', data.get('result', data))
            if isinstance(song, dict):
                return song.get('id')
        
        # Double check for race conditions/duplicates that might have happened between GET and POST
        if response.status_code in [400, 409]:
            get_res = requests.get(url, params=params, headers=headers)
            if get_res.status_code == 200:
                data = get_res.json()
                songs = data.get('result', data['songs'])
                if isinstance(songs, list) and len(songs) > 0:
                    return songs[0].get("id")
                elif isinstance(songs, dict) and songs.get("id"):
                    return songs.get("id")
                    
    except Exception as e:
        print(f"API Song Registration Error: {e}")
    
    return None

def store_fingerprints(song_id, fingerprints):
    """
    Bulk upload fingerprints for a specific song ID in batches of 30.
    """
    url = f"{BASE_URL}/fingerprints"
    headers = {"Authorization": f"Bearer {ADMIN_TOKEN}", "Content-Type": "application/json"}

    # Process in batches of 30
    for i in range(0, len(fingerprints), 30):
        batch = fingerprints[i : i + 30]
        payload = [
            {
                "song_id": song_id,
                "hash": fp_hash,
                "offset": timestamp
            }
            for fp_hash, timestamp in batch
        ]

        try:
            response = requests.post(url, json=payload, headers=headers)
            if response.status_code in [200, 201]:
                print(f"  Successfully uploaded batch of {len(payload)} fingerprints at {batch[0]}.")
            else:
                print(f"  Failed to upload batch: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"API Fingerprint Upload Error: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 insert_song.py <filename>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)
        
    metadata = get_metadata(file_path)
    if not metadata["name"]:
        metadata["name"] = os.path.splitext(os.path.basename(file_path))[0]
        
    print(f"Registering song: {metadata['name']}")
    song_id = select_or_insert_song(metadata, file_path)
    
    if not song_id:
        print("Could not obtain song ID from API (Server might be down).")
        sys.exit(1)
        
    print(f"Song ID: {song_id}")
    
    # Fingerprinting Configuration
    CLIP_DURATION_SEC = 10
    SAMPLE_RATE = 22050
    
    duration = metadata["duration"]
    print(f"Starting full song fingerprinting ({duration:.1f}s)...")
    
    # Process the entire song in 10-second segments
    for start_t in range(0, int(duration), CLIP_DURATION_SEC):
        end_t = min(start_t + CLIP_DURATION_SEC, duration)
        current_clip_duration = end_t - start_t
        
        if current_clip_duration < 1: # Skip tiny fragments at the end
            continue
            
        print(f"Processing clip: {start_t}s to {end_t}s...")
        try:
            # Load specific chunk
            y, _ = librosa.load(file_path, sr=SAMPLE_RATE, offset=start_t, duration=current_clip_duration)
            
            # Extract fingerprints
            peaks = get_peaks(y, SAMPLE_RATE)
            fps = generate_fingerprints(peaks)
            
            if fps:
                # Offset timestamps to be absolute relative to song start
                adjusted_fps = [(h, t + start_t) for h, t in fps]
                
                # Upload batch for this segment
                store_fingerprints(song_id, adjusted_fps)
            else:
                print(f"  No fingerprints found in this segment.")
            
        except Exception as e:
            print(f"  Error at {start_t}s: {e}")

    print("Fingerprinting pipeline complete.")
