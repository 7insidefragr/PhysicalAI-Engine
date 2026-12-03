"""Match the two timed Test 02 experimental stills to the experimental side of the movie."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image
from pypdf import PdfReader


def verify(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return actual


def measure(pdf, movie):
    pdf_hash = verify(pdf, "36b56e3ad3348efcf845852393f5d5cb0edbe5e46a002346693aa40f29d9e01a")
    movie_hash = verify(movie, "ee13c2a6cadfebc4c92f5829b0bafe07d869903756b48b5748af9c73a58654f2")
    reader = imageio_ffmpeg.read_frames(str(movie), output_params=["-vsync", "0"])
    try:
        meta = next(reader)
        w, h = meta["size"]
        frames = []
        for i, buf in enumerate(reader):
            if i >= 50:
                break
            im = Image.fromarray(np.frombuffer(buf, np.uint8).reshape(h, w, 3)).convert("L")
            frames.append(np.asarray(im.crop((400, 40, 800, 360)), dtype=float))
    finally:
        reader.close()
    # Interior region covers both incoming front and rising plume; omit photograph margins and inset.
    # The upper right video inset occupies x>=257, y<108. Mask it out of the comparison.
    use = np.zeros((320, 400), bool)
    use[65:285, 68:375] = True
    use[:108, 257:] = False
    photos = {obj.name: obj.image.convert("L") for obj in PdfReader(str(pdf)).pages[2].images}
    results = []
    for name, figure, experiment_s in (("R40.png", 2, 0.4), ("R41.jpg", 3, 0.56)):
        photo = photos[name]
        gray = np.asarray(photo)
        y, x = np.nonzero((gray < 100) & (np.arange(photo.width) > 0.475 * photo.width))
        box = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
        camera = np.asarray(photo.crop(box).resize((400, 320), Image.Resampling.BILINEAR), float)
        errors = [float(np.abs(frame[use] - camera[use]).mean()) for frame in frames]
        order = np.argsort(errors)
        best, runner = map(int, order[:2])
        results.append(
            dict(
                figure=figure,
                caption_time_s=experiment_s,
                camera_crop_in_figure=box,
                matched_movie_frame=best,
                movie_time_s=best / meta["fps"],
                mean_absolute_gray_error=errors[best],
                runner_up_frame=runner,
                runner_up_error=errors[runner],
            )
        )
    return dict(
        geometry="spheric02",
        water_depth_m=0.55,
        pdf_sha256=pdf_hash,
        movie_sha256=movie_hash,
        fps=meta["fps"],
        compared_frames=[0, len(frames) - 1],
        matches=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--movie", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = measure(a.pdf, a.movie)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
