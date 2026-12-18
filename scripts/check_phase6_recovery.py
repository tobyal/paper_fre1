"""Numerical test of the long-attention implementation. Synthetic data only."""
import importlib.util
import json
from pathlib import Path
import torch
from phase6_restart import long_attention
root=Path(__file__).resolve().parents[1]
torch.manual_seed(1111)
results={}
for family in ('RECAP-MSA','LNLN'):
    spec=importlib.util.spec_from_file_location('upstream',root/'baseline'/family/'models/basic_layers.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    layer=m.Attention(128,heads=8,dim_head=64,dropout=0.).eval()
    x=torch.randn(2,500,128,requires_grad=True)
    ref=layer(x,x,x)
    g=torch.autograd.grad(ref.square().mean(),x)[0]
    long_attention(layer)
    out=layer(x,x,x)
    g2=torch.autograd.grad(out.square().mean(),x)[0]
    torch.testing.assert_close(out,ref,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(g2,g,rtol=1e-5,atol=1e-9)
    results[family]=dict(cpu_float32_max_abs=(ref-out).abs().max().item(),input_grad_max_abs=(g-g2).abs().max().item())
print(json.dumps(results,indent=2))
