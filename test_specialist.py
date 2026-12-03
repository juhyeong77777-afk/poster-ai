import os, unittest, tempfile, subprocess, shutil, json
from pathlib import Path
from unittest.mock import patch
from poster_specialist import answer_specialist
from poster_video_studio import parse_edit,edit_video

class SpecialistTest(unittest.TestCase):
    def test_model(self):
        def fake(messages,model_override=None):
            self.assertEqual(model_override,'coder-test'); self.assertIn('코딩 전문가',messages[0]['content']); return 'ok'
        with patch.dict(os.environ,{'POSTER_CODE_MODEL':'coder-test'}): self.assertEqual(answer_specialist(fake,'system','code','test',[]),'ok')
    def test_parse(self):
        self.assertEqual(parse_edit('편집 세로 무음 1.5배 0:01~0:03')['ratio'],'세로')
        for bad in ['편집 세로 가로','편집 3배','편집 -i /tmp/x','편집 2~1']:
            with self.assertRaises(ValueError): parse_edit(bad)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg missing')
    def test_actual_video(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'source.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=160x120:r=15:d=3','-f','lavfi','-i','sine=frequency=440:duration=3','-c:v','libx264','-c:a','aac','-shortest',str(src)],check=True)
            result=edit_video(src,'편집 세로 무음 2배 0~2')
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(result)]))
            v=info['streams'][0]; self.assertEqual((v['width'],v['height']),(720,1280)); self.assertEqual(len(info['streams']),1); self.assertLess(abs(float(info['format']['duration'])-1),0.2); self.assertTrue(src.exists())
