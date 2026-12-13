"""Causal simulator-to-model tactile boundary, separately testable without CUDA."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from training.robotwin_tactile.tactile_force_field import TactileForceFieldCollector


def model_tactile_inputs(payload, protocol, cadence, expected_support):
    if protocol not in ('Z', 'T'):raise ValueError(protocol)
    future=np.arange(3,51,3,dtype=np.float32)[None]*np.float32(cadence)
    if payload is None:
        if protocol=='T':raise ValueError('Missing live tactile payload')
        force=np.zeros((2,4,3,10,14),dtype=np.float32)
        support=expected_support.astype(bool)
        times=np.array([[-cadence,0]],dtype=np.float32);valid=np.ones((1,2),bool)
    else:
        force=np.asarray(payload['force'],dtype=np.float32)
        support=np.asarray(payload['support'],dtype=bool)
        times=np.asarray(payload['times'],dtype=np.float64)-float(payload['observation_time'])
        valid=np.asarray(payload['valid'],dtype=bool).reshape(1,2)
        if force.shape!=(2,4,3,10,14) or times.shape!=(2,) or support.shape!=(4,10,14):
            raise ValueError('Tactile shape mismatch')
        if not np.isfinite(force).all() or not np.isfinite(times).all() or not np.isfinite(payload['observation_time']):
            raise ValueError('Non-finite tactile payload')
        if (times>1e-7).any() or (np.diff(times)<0).any():raise ValueError('Future leakage or reversed sensor timestamps')
        if not np.array_equal(support,expected_support):raise ValueError('Sensor geometry/support differs from training')
        if valid.all() and not times[1]>times[0]:raise ValueError('Two valid observations require distinct timestamps')
        # Complete frames are less than one native sensor period behind the camera.
        if valid[0,-1] and -times[-1] > cadence + 1e-6:raise ValueError('Stale tactile observation')
        times=times.astype(np.float32)[None]
    source_nonzero=int(np.count_nonzero(force))
    if protocol=='Z':
        # Preserve the published null-input time convention in Z, including bootstrap.
        force=np.zeros_like(force);times=np.array([[-cadence,0]],dtype=np.float32);valid=np.ones((1,2),bool)
    force=force*support[None,:,None]
    force[~valid[0]]=0
    return {'tactile_observed_source':force.transpose(1,0,2,3,4)[None].copy(),
            'tactile_observed_support_source':np.broadcast_to(support[None,:,None,None],(1,4,2,1,10,14)).copy(),
            'tactile_observed_frame_times':times,
            'tactile_future_query_times':future,
            'tactile_observed_valid':valid,
            'audit':{'protocol':protocol,'source_nonzero':source_nonzero,'input_nonzero':int(np.count_nonzero(force)),
                     'max_abs_force_n':float(np.abs(force).max()),'relative_observed_times':times.tolist(),
                     'valid':valid.tolist(),'zero_bootstrap':np.asarray(payload.get('zero_bootstrap',[False,False]),dtype=bool).tolist() if payload is not None else [False,False],'future_ground_truth_used':False}}


class ObservedScene:
    """Read-only observer around the exact native scene.step call."""
    def __init__(self, scene, collector):
        object.__setattr__(self,'_scene',scene);object.__setattr__(self,'_collector',collector)
        object.__setattr__(self,'audit',{'frames':0,'nonzero_frames':0,'max_abs_force_n':0.0,'per_pad_nonzero_frames':[0]*4,'per_pad_max_abs_force_n':[0.0]*4})
    def __getattr__(self,name):return getattr(self._scene,name)
    def __setattr__(self,name,value):setattr(self._scene,name,value)
    def step(self):
        result=self._scene.step()
        self._collector.record_physics_step()
        if self._collector.total_physics_steps % 15 == 0:
            payload=self._collector.get_completed_frames(1)[0]
            force=payload['force_canonical']
            pad_max=np.abs(force).reshape(4,-1).max(1)
            self.audit['per_pad_nonzero_frames']=[x+int(y>0) for x,y in zip(self.audit['per_pad_nonzero_frames'],pad_max)]
            self.audit['per_pad_max_abs_force_n']=[max(x,float(y)) for x,y in zip(self.audit['per_pad_max_abs_force_n'],pad_max)]
            self.audit['frames']+=1
            self.audit['nonzero_frames']+=int(np.count_nonzero(force)>0)
            self.audit['max_abs_force_n']=max(self.audit['max_abs_force_n'],float(np.abs(force).max()))
        return result


def attach_collector(env, robotwin_root, output):
    if isinstance(env.scene, ObservedScene):raise RuntimeError('Collector already attached')
    paths=[str(Path(robotwin_root)/'assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes'/name)
           for name in ['link7.STL','link8.STL','link7.STL','link8.STL']]
    collector=TactileForceFieldCollector(env.robot,env.scene,env.scene.get_timestep(),str(output),
        spec_version='TFA-2.0',height=10,width=14,mesh_paths=paths,native_frame_physics_steps=15,completed_frame_queue_size=64)
    collector.seed_zero_bootstrap_frame()
    env.scene=ObservedScene(env.scene,collector)
    return collector


def collector_observation(collector):
    frames=collector.get_completed_frames(2)
    if not frames:raise RuntimeError('Missing collector bootstrap')
    valid=[True]*len(frames)
    if len(frames)==1:
        # No fake previous timestamp: missing history is explicit and invalid.
        frames=[frames[0],frames[0]];valid=[False,True]
    support=frames[-1]['support_mask'].astype(bool)
    return {'force':np.stack([p['force_canonical'] for p in frames]),'support':support,
            'times':np.array([float(p['end_physics_step'])*collector.timestep for p in frames],dtype=np.float64),
            'valid':np.array(valid),'zero_bootstrap':np.array([bool(f.get('is_bootstrap',False)) for f in frames]), 'observation_time':collector.total_physics_steps*collector.timestep}
