"""Prepare same-origin GT audio and video for the official metric extractor."""
import argparse,csv,json,os,subprocess,time,wave
from pathlib import Path
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from pipeline.media import read_media
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tsv',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));started=time.perf_counter();count=0;skipped=0
for name in ['audio','video','done']:(a.output/name).mkdir(parents=True,exist_ok=True)
with a.tsv.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
for row in rows[rank::world]:
 identity=row['id'];src=a.root/(identity+'.mp4');raw=src.stat()
 audio=a.output/'audio'/(identity+'.wav');target=a.output/'video'/(identity+'.mp4');receipt=a.output/'done'/(identity+'.json')
 if receipt.is_file() and audio.is_file() and target.is_file():
  state=json.loads(receipt.read_text())
  if (state.get('schema')==1 and state.get('src_bytes')==raw.st_size and
      state.get('src_mtime_ns')==raw.st_mtime_ns and audio.stat().st_size==256044 and
      target.stat().st_size==state.get('video_bytes')):
   skipped+=1;continue
 data=read_media(src);origin=float(data['audio_origin'])
 audio_temp=audio.with_suffix('.tmp.wav')
 with wave.open(str(audio_temp),'wb') as f:
  f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes((data['audio'].clamp(-1,1).numpy()*32767).round().astype('<i2').tobytes())
 os.replace(audio_temp,audio)
 temp=target.with_suffix('.tmp.mp4')
 # Explicit media-time trim, shared with feature preparation. Never adjust by a test metric.
 subprocess.run([get_ffmpeg_exe(),'-v','error','-nostdin','-y','-threads','1','-copyts','-i',str(src),'-an','-vf',f'trim=start={origin:.9f}:duration=8.08,setpts=PTS-{origin:.9f}/TB','-fps_mode','passthrough','-c:v','libx264','-preset','fast','-crf','18','-threads','1',str(temp)],check=True)
 os.replace(temp,target)
 receipt_temp=receipt.with_suffix('.tmp.json')
 receipt_temp.write_text(json.dumps({'schema':1,'src_bytes':raw.st_size,'src_mtime_ns':raw.st_mtime_ns,
   'video_bytes':target.stat().st_size,'origin':origin}))
 os.replace(receipt_temp,receipt);count+=1
(a.output/f'timing-r{rank}.json').write_text(json.dumps({'rank':rank,'samples':count,
 'skipped':skipped,'seconds':time.perf_counter()-started},indent=2))
