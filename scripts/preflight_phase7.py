"""Phase 7 preflight. No optimization step or test-set inference."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R/'exp_code')]
from exp_code.train_minimal import (CAREMSA_Minimal, CARELoss_Minimal, setup_seed, DATASET_META,
                                    RawSplitCache, compute_robust_train_stats, FastTrainDataset)
Q = R/'results/convergence/phase7'
PARENT = R/'configs/convergence/phase5/G03.json'
CFG = R/'configs/convergence/phase7/G07.json'
files = [PARENT, CFG] + [R/f'exp_code/{s}.py' for s in
    ['train_minimal','care_minimal','train_care','train_converge','care_msa','care_refine']] + [R/'scripts/eval_harness.py']
def hashes():
    return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def check(ds, seed):
    cache = RawSplitCache(ds)
    cache.splits.pop('test',None)
    tr = cache.splits['train']
    ca,cb = [json.loads(p.read_text()) for p in (PARENT,CFG)]
    changes = {k for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k)}
    assert changes == {'config_name','description','phase','parent_config','use_branch_supervision','w_uni'}
    assert not any(cb[k] for k in ('use_branch_supervision','use_beta_nll','use_variance_head',
        'use_variance_routing','use_ranking_loss','w_uni','use_syn_fusion','use_rec_comp_bias','use_rec_comp_gate'))
    assert all(cb[k] for k in ('use_cm_mlr','use_complete_branch','use_local_reconstruction','use_branch_prediction'))
    stats = sum([tuple(compute_robust_train_stats(tr[k],tr[k+'_lengths'])) for k in ('audio','vision')],())
    def make(c):
        for k in ('input_length','input_dims','bert_pretrained'):
            c[k] = DATASET_META[ds][k] if k=='bert_pretrained' else list(DATASET_META[ds][k])
        setup_seed(seed)
        model = CAREMSA_Minimal(c).cuda()
        model.set_input_stats(*stats)
        loss = CARELoss_Minimal(c,label_std=float(np.std(tr['labels'])))
        return model,loss
    (a,la),(b,lb) = make(ca),make(cb)
    assert a.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert a.count_parameters_phase5()==b.count_parameters_phase5()
    assert b.use_cross_modal_attn
    def blocked(*args,**kw):
        raise AssertionError('G07 branch auxiliary loss was called')
    lb._branch_aux_loss = blocked
    # Independent calls to the same mask generator and DataLoader as in train_minimal.
    def plan(c,s):
        d = FastTrainDataset(tr,base_seed=s,train_mode=c['train_mode'],whole_drop_prob=c['whole_drop_prob'])
        h = hashlib.sha256()
        for ep in (1,23,45):
            d.resample(ep)
            gen = torch.Generator().manual_seed(s*100003+ep)
            dl = DataLoader(d,batch_size=c['batch_size'],shuffle=True,num_workers=0,drop_last=False,generator=gen)
            it = iter(dl)
            if s==seed and ep==1:
                batch = next(it)
            else:
                next(it)
            h.update(gen.get_state().numpy().tobytes())
            for k in ('text_m','vision_m','audio_m','mr_l','mr_a','mr_v'):
                h.update(np.ascontiguousarray(getattr(d,k)))
        return h.hexdigest(),batch if s==seed else None
    digests = {}
    for s in (1111,1112,1113):
        h,x = plan(ca,s)
        hh,z = plan(cb,s)
        assert h==hh
        digests[s] = h
        if s==seed:
            assert all(torch.equal(x[k],z[k]) for k in x if k!='labels')
            batch = x
    y = batch['labels']['M'].cuda()
    def forward(m,l):
        setup_seed(seed+1234)
        inc,full = [tuple(batch[k+suffix].cuda() for k in ('vision','audio','text')) for suffix in ('_m','')]
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            o = m(inc,full,batch['audio_valid_mask'].cuda(),batch['vision_valid_mask'].cuda())
            t,d = l(o,y)
        return o,t,d
    for train in (False,True):
        a.train(train)
        b.train(train)
        with torch.no_grad():
            oa,ta,da = forward(a,la)
        with torch.set_grad_enabled(train):
            ob,tb,db = forward(b,lb)
        for u,v in [(oa,ob),(oa['comp_out'],ob['comp_out'])]:
            for k in ('uni_mu','sentiment_preds','comp','pi'):
                assert torch.equal(u[k],v[k])
            assert all(torch.equal(l,r) for l,r in zip(u['hat_latents'],v['hat_latents']))
            assert v['uni_var'] is None
            assert torch.equal(v['sentiment_preds'].flatten(),v['uni_mu'].float().mean(1))
        assert all(db[k]=='inactive' for k in ('branch_sl1_loss','branch_beta_nll_loss','complete_branch_aux_loss','ranking_loss'))
        assert da['branch_sl1_loss']>0 and da['complete_branch_aux_loss']>0
        assert da['task_loss']==db['task_loss'] and da['reconstruction_loss']==db['reconstruction_loss']
        assert abs(da['complete_task_loss']-.30*da['complete_branch_aux_loss']-db['complete_task_loss'])<1e-6
        residual = float(tb.detach())-db['task_loss']-cb['w_comp_task']*db['complete_task_loss']-cb['w_rec']*db['reconstruction_loss']
        assert abs(residual)<1e-6
    weights = [head[4].weight for head in b.uni_heads]
    gradients = {}
    for k,o in [('partial',ob),('complete',ob['comp_out'])]:
        task = lb._task_loss(o['sentiment_preds'].flatten().float(),y.flatten().float())
        g = torch.autograd.grad(task,weights,retain_graph=True)
        assert all(torch.isfinite(w).all() and w[0].norm()>0 and w[1].norm()==0 for w in g)
        gradients[k] = [float(w[0].norm()) for w in g]
    tb.backward()
    assert all(w.grad[0].norm()>0 and w.grad[1].norm()==0 for w in weights)
    return dict(seed=seed,initialization_max_diff=0,forward_eval_train_both_paths_max_diff=0,
        mask_and_order_rng_sha256_epochs_1_23_45=digests,paired_batch=True,
        changed_keys=sorted(changes),G03=da,G07=db,loss_identity_error=residual,
        joint_task_only_head_grad_norms_LAV=gradients,variance_grad_max=0,
        auxiliary_calls=0,active_non_bert=b.count_parameters_phase5()['active_non_bert_parameters'])

if __name__=='__main__':
    report = dict(inputs=hashes(),started=time.time(),datasets={})
    for ds in ['mosi','sims']:
        report['datasets'][ds]=check(ds,1111)
        print(ds,report['datasets'][ds],flush=True)
    report.update(passed=True,finished=time.time())
    (Q/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
