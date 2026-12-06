from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[2]

def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()

