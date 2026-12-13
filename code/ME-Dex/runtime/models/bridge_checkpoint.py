"""Strict, explicit warm start from Forward into the zero-gated new architecture."""
import torch


@torch.no_grad()
def load_forward_warm_start(model, state):
    target=model.state_dict()
    new={k for k in target if '.relation_bridge.' in k}
    if not new:
        raise ValueError('Target has no interval bridge; use ordinary strict loading')
    missing=set(target)-set(state)
    unexpected=set(state)-set(target)
    mismatched=[k for k in set(target)&set(state) if target[k].shape!=state[k].shape]
    if missing!=new or unexpected or mismatched:
        raise ValueError(f'Invalid Forward warm start: missing={sorted(missing-new)[:10]}, unexpected={sorted(unexpected)[:10]}, shapes={mismatched[:10]}')
    for name,p in model.named_parameters():
        if '.relation_bridge.gamma' in name:
            if torch.count_nonzero(p).item():
                raise ValueError('Warm start requires zero bridge gates')
    model.load_state_dict(state,strict=False)
    return {'status':'PASS','loaded_tensors':len(state),'new_bridge_tensors':len(new),
            'new_parameters_initialized':True,'trained_bridge':False}
