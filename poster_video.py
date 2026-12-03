import json
import os
import re
import shutil
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path


def seconds(value):
    fields = value.strip().split(":")
    if len(fields) > 3 or not re.fullmatch(r"(?:[0-9]+:){0,2}[0-9]+(?:\.[0-9]+)?", value.strip()):
        raise ValueError("시간은 2:05 또는 125.5처럼 입력해 줘.")
    total = Decimal(0)
    for index, field in enumerate(fields):
        part = Decimal(field)
        if index and part >= 60:
            raise ValueError("콜론 뒤의 분·초는 60보다 작아야 해.")
        total = total * 60 + part
    return total


def trim(source, request):
    match = re.fullmatch(r"\s*([0-9.:]+)\s*초?\s*(?:부터|~)\s*([0-9.:]+)\s*초?\s*(?:까지)?\s*(?:잘라\s*줘|저장해\s*줘)?[.!]?\s*", request)
    if not match:
        raise ValueError("예시처럼 입력해 줘. 0:10부터 0:25까지 잘라줘")
    start, end = map(seconds, match.groups())
    if start >= end:
        raise ValueError("끝 시간은 시작 시간보다 뒤여야 해.")
    source = source.resolve(strict=True)
    for name in ("ffprobe", "ffmpeg"):
        if not shutil.which(name):
            raise ValueError(f"{name} 설치와 PATH 설정이 필요해. README.txt를 확인해 줘.")
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
                           "stream=index,duration:format=duration", "-of", "json", str(source)],
                          check=True, capture_output=True)
    media = json.loads(info.stdout)
    if not media["streams"]:
        raise ValueError("영상 트랙이 없는 파일이야.")
    track = media["streams"][0]
    duration = track.get("duration") or media["format"].get("duration")
    if not duration or duration == "N/A":
        raise ValueError("영상 길이를 읽을 수 없어.")
    if end > Decimal(duration):
        raise ValueError(f"끝 시간이 영상 길이({duration}초)를 넘어가.")
    fd, temp = tempfile.mkstemp(suffix=".mp4", dir=source.parent)
    os.close(fd)
    try:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-ss", str(start), "-i", str(source), "-t", str(end - start),
                        "-map", f"0:{track['index']}", "-map", "0:a:0?", "-c:v", "libx264",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-movflags", "+faststart", temp], check=True)
        suffix = Path(temp).stem
        target = source.with_name(f"{source.stem}_clip_{suffix}.mp4")
        with target.open("xb") as output:
            try:
                with open(temp, "rb") as clip:
                    shutil.copyfileobj(clip, output)
            except BaseException:
                output.close()
                target.unlink()
                raise
        return target
    finally:
        Path(temp).unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        path = input("원본 영상 파일을 이 창에 끌어다 놓고 Enter를 눌러 줘.\n> ").strip().strip('"')
        request = input("저장할 구간을 입력해 줘. 예시 0:10부터 0:25까지 잘라줘\n> ")
        print("저장 완료", trim(Path(path), request))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print("편집 실패", error)
        raise SystemExit(1)
