import torch
import torch.nn.functional as F
from diffsynth.models.rgb_pair_flow_action_amf import RGBPairFlowAMF, FactorizedDelRoPE

def test_carrier_uses_early_q_late_kv():
 torch.manual_seed(9)
 m=RGBPairFlowAMF(64,4);grid=(3,2,3);n=6
 q,k,v=[torch.randn(2,18,64) for _ in range(3)]
 actual=m.build_carrier(rgb_query_rope=q,rgb_key_rope=k,rgb_value=v,rgb_grid=grid,action_sequence=32).tensor
 expected=[]
 for a,b in [(0,1),(1,2),(0,2)]:
  def h(x,t):return x[:,t*n:(t+1)*n].reshape(2,n,4,16).transpose(1,2)
  expected.append(F.scaled_dot_product_attention(h(q,a),h(k,b),h(v,b)).transpose(1,2).reshape(2,n,64))
 torch.testing.assert_close(actual,torch.cat(expected,dim=1))
 layout=m.layout_factory.pair(grid,32,q.device)
 assert layout.pair_spans.reshape(3,n)[:,0].tolist()==[-16,-16,-32]
 assert layout.anchor_times.reshape(3,n)[:,0].tolist()==[0,16,0]

def test_negative_span_is_inverse_rotation():
 m=FactorizedDelRoPE(64,4);x=torch.randn(1,2,64);p=torch.tensor([4,8]);z=torch.zeros(2,dtype=torch.long)
 rotated=m(x,span=p,anchor=z,y=z,x=z)
 restored=m(rotated,span=-p,anchor=z,y=z,x=z)
 torch.testing.assert_close(restored,x,atol=1e-6,rtol=1e-5)
