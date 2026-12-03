"""Original synthetic visual fixtures in Qwen VL conversation format, no personal images."""
import argparse,json,subprocess,shutil
from pathlib import Path

def build(root):
    from PIL import Image,ImageDraw
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    colors={'빨강':'red','파랑':'blue','초록':'green','노랑':'yellow'}
    train=[];test=[]
    for split,rows,shapes in [('train',train,['rectangle','ellipse']),('holdout',test,['triangle'])]:
        for color,rgb in colors.items():
            for side,x in [('왼쪽',24),('오른쪽',168)]:
                for shape in shapes:
                    img=Image.new('RGB',(256,160),'white');d=ImageDraw.Draw(img)
                    if shape=='triangle':d.polygon([(x,110),(x+64,110),(x+32,40)],fill=rgb)
                    else:getattr(d,shape)((x,40,x+64,110),fill=rgb)
                    filename=f'{split}_{len(rows)}.png';img.save(root/filename)
                    rows.append({'image':filename,'conversations':[{'from':'human','value':'<image>\n도형의 색과 화면에서의 위치는?'},{'from':'gpt','value':f'{color}, {side}'}]})
    if shutil.which('ffmpeg'):
        for split,rows,pairs in [('train',train,[('빨강','파랑'),('초록','노랑')]),('holdout',test,[('파랑','초록')])]:
            for first,second in pairs:
                filename=f'{split}_video_{len(rows)}.mp4'
                subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',f'color={colors[first]}:s=128x96:r=10:d=1','-f','lavfi','-i',f'color={colors[second]}:s=128x96:r=10:d=1','-filter_complex','[0:v][1:v]concat=n=2:v=1:a=0','-c:v','libx264','-pix_fmt','yuv420p',str(root/filename)],check=True,timeout=30)
                rows.append({'video':filename,'conversations':[{'from':'human','value':'<video>\n처음과 마지막 화면의 색 순서는?'},{'from':'gpt','value':f'{first}, {second}'}]})
    for name,rows in [('train',train),('holdout',test)]: (root/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    return len(train),len(test)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();print(build(a.output))
