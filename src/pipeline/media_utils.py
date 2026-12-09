import os
import shutil
import subprocess
import pandas as pd

REQUIRED_GPS_COLS = {"timestamp_sec", "latitude", "longitude", "speed_kmh"}


def normalize_video(src_path: str, fps: int = 30) -> str:
    """Browser recordings (webm, variable fps) -> constant-fps H.264 mp4,
    so frame_idx / fps lines up with the GPS timestamps."""
    if not shutil.which("ffmpeg"):
        return src_path
    dst_path = os.path.splitext(src_path)[0] + "_cfr.mp4"
    cmd = ["ffmpeg", "-y", "-i", src_path, "-r", str(fps), "-vsync", "cfr",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", dst_path]
    result = subprocess.run(cmd, capture_output=True)
    return dst_path if result.returncode == 0 and os.path.exists(dst_path) else src_path


def validate_gps_csv(csv_path: str) -> str | None:
    """Returns an error message, or None if the CSV is usable."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return f"Unreadable GPS CSV: {e}"
    if not REQUIRED_GPS_COLS.issubset(df.columns):
        return f"GPS CSV needs columns: {', '.join(sorted(REQUIRED_GPS_COLS))}"
    if len(df) < 2:
        return "GPS CSV needs at least 2 rows."
    return None