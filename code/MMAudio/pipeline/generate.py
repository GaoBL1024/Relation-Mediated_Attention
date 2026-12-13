"""Generate from cached video/text conditions; no ground-truth audio is used as input."""
import argparse,hashlib,json,os,time,wave
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader,Subset
from mmaudio.data.extracted_vgg import ExtractedVGG
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.utils.features_utils import FeaturesUtils
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--generation-seed',type=int,default=None);p.add_argument('--limit',type=int,default=None);a=p.parse_args()
c=json.loads(a.config.read_text());rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local)
if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=30))
a.output.mkdir(parents=True,exist_ok=True)
net=get_my_mmaudio(c['model'],delta_config=c.get('delta')).cuda().eval();net.load_weights(torch.load(a.weights,map_location='cpu',weights_only=True))
features=FeaturesUtils(tod_vae_ckpt=c['vae_16k_ckpt'],bigvgan_vocoder_ckpt=c['bigvgan_vocoder_ckpt'],mode='16k',enable_conditions=False,need_vae_encoder=False).cuda().eval()
fm=FlowMatching(c['sampling']['min_sigma'],c['sampling']['method'],c['sampling']['num_steps'])
ds=ExtractedVGG(a.cache/'data.tsv',premade_mmap_dir=a.cache,data_dim=c['data_dim'])
count=len(ds) if a.limit is None else min(len(ds),a.limit)
if count<=0:raise ValueError('Empty generation selection')
loader=DataLoader(Subset(ds,list(range(rank,count,world))),batch_size=a.batch_size,num_workers=2)
torch.cuda.synchronize();start=time.perf_counter();n=0
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for data in loader:
  vf=data['clip_features'].cuda();sf=data['sync_features'].cuda();tf=data['text_features'].cuda()
  conditions=net.preprocess_conditions(vf,sf,tf,data['clip_pts'].cuda(),data['audio_pts'].cuda(),data['video_exist'].cuda(),spatial_features=data['spatial_features'].cuda() if 'spatial_features' in data else None)
  empty=net.get_empty_conditions(len(vf));noise=[]
  for identity in data['id']:
   seed=(int(hashlib.sha256(identity.encode()).hexdigest()[:12],16)+(c['seed'] if a.generation_seed is None else a.generation_seed))%(2**63-1)
   noise.append(torch.randn(net.latent_seq_len,net.latent_dim,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed)))
  x0=torch.stack(noise)
  z=fm.to_data(lambda t,x:net.ode_wrapper(t,x,conditions,empty,c['cfg_strength']),x0)
  audio=features.vocode(features.decode(net.unnormalize(z))).float().cpu()
  for identity,out in zip(data['id'],audio):
   out=out.flatten()[:128000]
   if out.numel()!=128000 or not torch.isfinite(out).all():raise RuntimeError('Invalid generated audio')
   temp=a.output/(identity+'.tmp')
   with wave.open(str(temp),'wb') as f:
    f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes((out.clamp(-1,1).numpy()*32767).round().astype('<i2').tobytes())
   os.replace(temp,a.output/(identity+'.wav'));n+=1
torch.cuda.synchronize();row={'rank':rank,'world_size':world,'samples':n,'seconds':time.perf_counter()-start,'steps':c['sampling']['num_steps'],'cfg':c['cfg_strength'],'generation_seed':c['seed'] if a.generation_seed is None else a.generation_seed,'scope':'full' if a.limit is None else 'smoke_subset','selected_samples':count}
(a.output/f'timing-r{rank}.json').write_text(json.dumps(row,indent=2))
if world>1:dist.barrier();dist.destroy_process_group()
print(json.dumps(row))
