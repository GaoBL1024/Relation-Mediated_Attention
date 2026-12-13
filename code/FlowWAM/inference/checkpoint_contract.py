"""Strict identity and loaded-module checks for the pinned reverse checkpoint."""
from pathlib import Path
import json,struct

def check_checkpoint(path):
    path=Path(path)
    with path.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        assert 0<length<10000000, 'invalid safetensors header'
        header=json.loads(f.read(length));data_start=8+length
        metadata=header.get('__metadata__',{})
        # Provenance is pinned by release manifest SHA; source tensor metadata is not rewritten.
        assert metadata.get('direction') == 'reverse'
        assert metadata.get('source_step') == '20000' and metadata.get('source_training_experiment') == '945980'
        expected={}
        for i in range(30):
            expected[f'blocks.{i}.rgb_pair_flow_amf.identity']=[2,0,-1]
            expected[f'action_expert.blocks.{i}.cross_attn.rgb_pair_action_amf.identity']=[2,1,-1]
        identities={k for k in header if 'rgb_pair' in k and k.endswith('.identity')}
        assert identities==set(expected), 'reverse requires all 30 Flow and 30 Action identities'
        for name,want in expected.items():
            item=header[name];assert item['shape']==[3] and item['dtype']=='I64'
            f.seek(data_start+item['data_offsets'][0])
            assert list(struct.unpack('<qqq',f.read(24)))==want, 'wrong direction: '+name
            prefix=name.removesuffix('identity')
            for suffix in ('head_gate','pair_kv.weight','pair_kv.bias','pair_norm_k.weight'):
                assert prefix+suffix in header, 'missing branch weight '+prefix+suffix
        for prefix in ('blocks.','flow_stream.','action_expert.'):
            assert any(k.startswith(prefix) for k in header), 'missing '+prefix
        assert data_start+max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')==path.stat().st_size
    return dict(direction='reverse',schema_version=2,flow_layers=30,action_layers=30,
                checkpoint_step=20000,training_experiment=945980,tensors=len(header),bytes=path.stat().st_size)

def require_complete_load(missing,unexpected,label):
    if missing or unexpected:
        raise RuntimeError(f'{label}: incomplete reverse load missing={missing} unexpected={unexpected}')

def check_modules(dit,action):
    for blocks,flow in ((dit.blocks,True),(action.blocks,False)):
        assert len(blocks)==30
        for b in blocks:
            branch=b.rgb_pair_flow_amf if flow else b.cross_attn.rgb_pair_action_amf
            assert branch.direction=='reverse' and branch.schema_version==2
            assert branch.identity.tolist()==[2,0 if flow else 1,-1]
    return dict(direction='reverse',schema_version=2,flow_layers=30,action_layers=30)

if __name__=='__main__':
    import sys
    print(json.dumps(check_checkpoint(sys.argv[1]),indent=2))
