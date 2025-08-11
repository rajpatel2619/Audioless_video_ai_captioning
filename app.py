import os
import warnings
import subprocess
from PIL import Image
from transformers import pipeline
from tqdm import tqdm
from rapidfuzz.distance import Levenshtein
from tkinter import Tk, filedialog

# --- Suppress noisy warnings ---
warnings.filterwarnings("ignore", category=UserWarning, module="urllib3")
os.environ["TK_SILENCE_DEPRECATION"] = "1"  # hide macOS Tkinter warning


def extract_frames(video_path, out_dir, fps=1):
    """Extract frames from the video using ffmpeg."""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps}",
        os.path.join(out_dir, "frame_%06d.jpg")
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def caption_frames(frames_dir, model_id="Salesforce/blip-image-captioning-large", device=-1):
    """Run image captioning model on all frames."""
    pipe = pipeline(
        "image-to-text",
        model=model_id,
        device=device,
        max_new_tokens=64  # instead of max_length
    )
    frames = sorted(
        [os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.lower().endswith(".jpg")]
    )
    captions = []
    for frame in tqdm(frames, desc="Captioning frames"):
        img = Image.open(frame).convert("RGB")
        txt = pipe(img)[0]["generated_text"].strip()
        captions.append((frame, txt))
    return captions


def group_captions(captions, fps, similarity_thresh=0.6):
    """Group similar captions into time ranges."""
    groups = []
    if not captions:
        return groups
    cur_text = captions[0][1]
    cur_start_idx = 0
    for i in range(1, len(captions)):
        sim = 1 - (Levenshtein.normalized_distance(cur_text, captions[i][1]))
        if sim < similarity_thresh:
            groups.append((cur_start_idx, i - 1, cur_text))
            cur_start_idx = i
            cur_text = captions[i][1]
    groups.append((cur_start_idx, len(captions) - 1, cur_text))
    return [
        (idx + 1, start / fps, (end + 1) / fps, text)
        for idx, (start, end, text) in enumerate(groups)
    ]


def seconds_to_srt_time(s):
    hrs = int(s // 3600)
    s -= hrs * 3600
    mins = int(s // 60)
    s -= mins * 60
    secs = int(s)
    msecs = int((s - secs) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{msecs:03d}"


def write_srt(srt_items, out_path):
    """Write captions to SRT file."""
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, start_s, end_s, text in srt_items:
            f.write(f"{idx}\n")
            f.write(f"{seconds_to_srt_time(start_s)} --> {seconds_to_srt_time(end_s)}\n")
            f.write(text + "\n\n")


if __name__ == "__main__":
    # Hide main Tkinter window
    root = Tk()
    root.withdraw()

    print("📂 Please select a video file...")
    video_path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")]
    )
    if not video_path:
        print("No file selected. Exiting.")
        exit()

    # Parameters
    fps = 1  # frames per second to sample
    model_id = "Salesforce/blip-image-captioning-large"
    temp_dir = "frames_tmp"
    out_srt = os.path.splitext(os.path.basename(video_path))[0] + ".srt"

    print("🎬 Extracting frames...")
    extract_frames(video_path, temp_dir, fps=fps)

    print("🤖 Generating captions...")
    captions = caption_frames(temp_dir, model_id=model_id, device=-1)  # device=-1 means CPU

    print("📑 Grouping captions...")
    groups = group_captions(captions, fps=fps, similarity_thresh=0.6)

    print("💾 Saving captions to file...")
    write_srt(groups, out_srt)

    print(f"✅ Captions saved to {out_srt}")
