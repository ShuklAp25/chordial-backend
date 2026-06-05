import os
import tempfile
from typing import Any

import librosa
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
import requests
import httpx

from fastapi.middleware.cors import CORSMiddleware
from fingerprinting import get_peaks, generate_fingerprints

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_AUDIO_BYTES = 1411800 # 256 * 1024


@app.post("/fragments")
async def fragments(
    request: Request,
    x_audio_duration_seconds: int = Header(default=10),
):
    content_type = request.headers.get("content-type", "")

    allowed = (
        "audio/mp4" in content_type
        or "audio/m4a" in content_type
        or "audio/aac" in content_type
        or "application/octet-stream" in content_type
    )

    if not allowed:
        raise HTTPException(
            status_code=415,
            detail={
                "error": "unsupported_content_type",
                "received": content_type,
            },
        )

    audio_bytes = await request.body()

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "error": "payload_too_large",
                "maxBytes": MAX_AUDIO_BYTES,
                "receivedBytes": len(audio_bytes),
            },
        )

    # M4A is usually MPEG-4 audio, so .m4a is a safe temp suffix.
    with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        # Load audio and generate fingerprints
        y, sr = librosa.load(tmp_path, sr=None)
        peaks = get_peaks(y, sr)
        fingerprints_with_time = generate_fingerprints(peaks)
        # Reformat fingerprints to match API expectation: [{hash: string, offset: number}]
        formatted_fingerprints = [
            {"hash": fp_hash, "offset": round(offset, 4)} # Round offset to 4 decimal places for consistency
            for fp_hash, offset in fingerprints_with_time
        ]
        # Chordial API details
        api_url = "https://chordial-api.mike-r-karras.workers.dev/lookup"
        bearer_token = "5d3c8f8b6b9f4f0e9f8f3d8c7a1b2e4f6c9d0a8b7e3f1c2d4a5b6c7d8e9f0a1"
        
        payload = {
            "fingerprints": formatted_fingerprints
        }
        
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json"
        }

        print(f"DEBUG: Sending {len(formatted_fingerprints)} fingerprints to {api_url}")

        response = requests.post(
            api_url,
            json=payload,
            headers=headers,
            timeout=20,
        )

        print("DEBUG chordial api status:", response.status_code)
        print("DEBUG chordial api body:", response.text)

        return JSONResponse(
            status_code=response.status_code,
            content=response.json() if "application/json" in response.headers.get("content-type", "") else {"raw_response": response.text},
        )

    except Exception as exc:
        print(f"ERROR during processing: {str(exc)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "internal_server_error",
                "message": str(exc),
            },
        )

    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

@app.get("/pdf-proxy")
async def pdf_proxy(url: str = Query(...)):
    from urllib.parse import urlparse

    parsed = urlparse(url)

    # if parsed.hostname not in ALLOWED_HOSTS:
    # raise HTTPException(status_code=403, detail="Host not allowed")

    headers = {
        "Referer": "https://sanjoseukeclub.org/songs",
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/pdf,*/*",
    }

    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url, headers=headers)

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail="Failed to fetch PDF",
        )

    content_type = response.headers.get("content-type", "")

    if "pdf" not in content_type.lower():
        raise HTTPException(status_code=415, detail="Remote file is not a PDF")

    return StreamingResponse(
        iter([response.content]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": "inline; filename=document.pdf",
            "Cache-Control": "private, max-age=300",
        },
    )
