"""Allowlisted local FFmpeg edits; no AI-generated shell or filter execution."""
import re
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from decimal import Decimal
from poster_video import seconds

RATIOS = {'세로': (720,1280), '가로': (1280,720), '정사각형': (720,720)}

def parse_edit(request):
    words = request.strip().split()
    if not words or words.pop(0) != '편집':
        raise ValueError('편집 세로 무음 1.5배 0:10~0:25 형식으로 입력하세요.')
    opts = {}
    for word in words:
        if word in RATIOS: key, val = 'ratio', word
        elif word == '무음': key, val = 'mute', True
        elif word in ('0.5배','1배','1.25배','1.5배','2배'): key, val = 'speed', Decimal(word[:-1])
        elif re.fullmatch(r'[0-9.:]+~[0-9.:]+',word):
            key, val = 'range', tuple(map(seconds,word.split('~')))
            if val[0] >= val[1]: raise ValueError('구간 시작은 끝보다 앞이어야 합니다.')
        else: raise ValueError('지원하지 않는 편집 옵션: '+word)
        if key in opts: raise ValueError('중복 편집 옵션: '+word)
        opts[key] = val
    if not opts: raise ValueError('편집 옵션을 하나 이상 선택하세요.')
    return opts

def edit_video(source, request):
    opts = parse_edit(request)
    source = Path(source).resolve(strict=True)
    if not all(shutil.which(x) for x in ('ffmpeg','ffprobe')): raise ValueError('FFmpeg와 ffprobe 설치가 필요합니다.')
    probe = subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(source)],check=True,capture_output=True,timeout=30)
    media = json.loads(probe.stdout)
    video = next((s for s in media['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')),None)
    if not video: raise ValueError('영상 트랙이 없습니다.')
    duration = Decimal(media['format']['duration'])
    if not duration.is_finite() or not 0 < duration <= 3600: raise ValueError('1시간 이하 영상만 지원합니다.')
    start,end = opts.get('range',(Decimal(0),duration))
    if end > duration: raise ValueError('구간이 영상 길이를 초과합니다.')
    speed=opts.get('speed',Decimal(1))
    filters=[]
    if 'ratio' in opts:
        w,h=RATIOS[opts['ratio']]
        filters += [f'scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2',f'pad={w}:{h}:(ow-iw)/2:(oh-ih)/2', 'setsar=1']
    else: filters.append('pad=ceil(iw/2)*2:ceil(ih/2)*2')
    if speed != 1: filters.append(f'setpts=PTS/{speed}')
    args=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-ss',str(start),'-i',str(source),'-t',str((end-start)/speed),'-map',f'0:{video["index"]}','-vf',','.join(filters),'-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-threads','2']
    audio=next((s for s in media['streams'] if s['codec_type']=='audio'),None)
    if opts.get('mute') or not audio: args+=['-an']
    else:
        args+=['-map',f'0:{audio["index"]}','-c:a','aac']
        if speed != 1: args+=['-af',f'atempo={speed}']
    # Bound decode to the chosen source interval, including speed changes.
    args[args.index('-i'):args.index('-i')]=['-t',str(end-start)]
    with tempfile.TemporaryDirectory(dir=source.parent) as folder:
        target=Path(folder)/'result.mp4'
        subprocess.run(args+['-movflags','+faststart',str(target)],check=True,timeout=1800,capture_output=True)
        with tempfile.NamedTemporaryFile(prefix=source.stem+'_edited_',suffix='.mp4',dir=source.parent,delete=False) as f:
            output=Path(f.name)
            try:
                with target.open('rb') as stream: shutil.copyfileobj(stream,f)
            except BaseException:
                f.close(); output.unlink(missing_ok=True); raise
        return output
