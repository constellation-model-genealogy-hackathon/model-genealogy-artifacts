"""Reduced normal ZeRO trainer, real Gloo+CPUAdam, private synthetic EnvScaler protocol."""
import contextlib, hashlib, json, os, shutil, tempfile, threading, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import torch
import torch.distributed as dist
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Apertus1p5TextConfig, Apertus1p5TextForCausalLM, PreTrainedTokenizerFast
from genealogy_artifacts import posttrain_zero3 as z
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
from genealogy_artifacts.posttrain_rollouts import Trajectory
from genealogy_artifacts.recipe import identity
from genealogy_artifacts.posttrain_hybrid import planned_layout
from genealogy_artifacts.posttrain_weights import read_config, construct_sharded_model

q=Path(__file__).resolve().parent
root=Path(os.environ['CONTROL_DIR']); family='gpt20'
info={'test_worker':'native-protocol-cpu-parent-qa'}
calls={}
class Worker(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        m=self.path.rsplit('/',1)[-1]
        data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        calls[m]=calls.get(m,0)+1
        if m=='info':out=info
        elif m=='reset':out=dict(session=data['task_id'], introduction='sandbox',task='task '+data['task_id'], tools={})
        elif m=='step':out=dict(done=True,reward=1.0,observation='done')
        else:out={}
        b=json.dumps(out).encode()
        self.send_response(200);self.send_header('content-type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)

def build(url):
    parent=root/'parent'
    torch.manual_seed(8102)
    vocab=['[unk]','[pad]','[eos]','user','assistant','task','sandbox','one','two']+[str(i) for i in range(55)]
    backend=Tokenizer(WordLevel({v:i for i,v in enumerate(vocab)},unk_token='[unk]'))
    backend.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[unk]',pad_token='[pad]',eos_token='[eos]',
        chat_template="{% for m in messages %}{{m.role}} {{m.content}} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}")
    tok.save_pretrained(parent)
    from transformers import GptOssConfig, GptOssForCausalLM
    cfg=GptOssConfig(vocab_size=64,hidden_size=32,intermediate_size=32,head_dim=16,num_hidden_layers=1,
        num_attention_heads=8,num_key_value_heads=1,num_local_experts=8,num_experts_per_tok=1,pad_token_id=1,
        bos_token_id=3,eos_token_id=2,tie_word_embeddings=False,rope_parameters={"rope_type":"yarn","rope_theta":150000.,
        "factor":32.,"original_max_position_embeddings":4096,"beta_fast":32.,"beta_slow":1.,"truncate":False})
    GptOssForCausalLM(cfg).to(torch.bfloat16).save_pretrained(parent)
    data={}
    for name,n in [('rl',32),('evaluation',17)]:
        p=root/(name+'.json');p.write_text(json.dumps([{'task_id':name+'-'+str(i)} for i in range(n)]))
        data[name]=dict(kind='envscaler',path=str(p),url=url,worker_sha256=identity(info),partition=name,manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),num_samples=n,max_turns=1,max_observation_tokens=8)
    doc=dict(version=2,seed=8102,model=dict(checkpoint=str(parent),lora=None,activation_checkpointing=False),datasets=data,
        stages=[dict(kind='rl',name='rl',mix={'rl':1.},steps=3,batch_size=4,samples_per_prompt=2,micro_batch_size=2,
                     agent_micro_batch_size=2,agent_rollout_batch_size=4,rollout_batch_size=4,rollout_backend='replicated_envscaler',
                     logprob_backend='selected',context=512,max_new_tokens=4,lr=.002,temperature=.8,checkpoint_every=2,export_at=[2],sync_first_checkpoint=True)],
        evaluations={'evaluation':dict(limit=17,context=512,max_new_tokens=4,batch_size=4)})
    (root/'recipe.yaml').write_text(yaml.safe_dump(doc))

def report(path):
    return json.loads((path/'resume-zero3.json').read_text())
class StopAfterInitial(Exception):pass
def main():
    import deepspeed
    from deepspeed.accelerator import set_accelerator
    from deepspeed.accelerator.cpu_accelerator import CPU_Accelerator
    os.environ.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1')
    rank=int(os.environ['RANK'])
    set_accelerator(CPU_Accelerator());torch.set_num_threads(1)
    dist.init_process_group('gloo')
    with patch.dict(deepspeed.ops.__compatible_ops__,deepspeed_shm_comm=False):
        deepspeed.init_distributed(dist_backend='gloo')
    with patch('socket.gethostname',return_value=f'fixture-host-{rank}'):
        mesh=z.Mesh(node_local_output=True)
    if rank==0:
        port_path=root/'worker-port'
        server=ThreadingHTTPServer(('127.0.0.1',int(port_path.read_text()) if port_path.exists() else 0),Worker)
        port_path.write_text(str(server.server_port))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        if not (root/'recipe.yaml').exists():build('http://127.0.0.1:'+str(server.server_port))
    dist.barrier()
    recipe=read_posttrain_recipe(root/'recipe.yaml')
    events=[]
    original=z.save_checkpoint
    evaluating=z.CollectiveRollouts.evaluate
    captured={}
    def evaluate(self,r,s,phase):
        events.append(phase)
        tasks=list(range(17))
        return {'evaluation': {'task_ids':tasks,'scores':[0.]*len(tasks),'count':len(tasks),
            'mean_reward':0.,'successes':0,'truncated':0,'generated_tokens':0}}
    counter=[0]
    def synthetic_rollout(self,batch,stage,seed):
        counter[0]+=1
        if counter[0]==2:
            state=report(out)
            assert state['step']==1 and len(state['checkpoint_files'])==3*mesh.world
            first=state['report']['stages']['rl']['steps'][0]
            assert first['checkpoint_seconds']>0 and first.get('checkpoint_mode')!='async'
            (out/f'first-native-rank-{rank}.json').write_text(json.dumps(dict(tag=state['tag'],step=state['step'],files=len(state['checkpoint_files']))))
        if rank==0 and stop_at and step0+counter[0]==stop_at:
            (out/'PAUSE_AFTER_CHECKPOINT').touch()
        if rank!=0:return None
        return [Trajectory(t,[3,5,7+(i+k)%3,2],[False,False,True,True],reward=float(k%2))
                for i,(_,t) in enumerate(batch) for k in range(2)]
    def preflight(source,config,path,mesh,**kw):
        with torch.device('meta'):model=construct_sharded_model(read_config(source))
        predicted=planned_layout(model,mesh.world,config['zero_optimization']['sub_group_size'],1.0)
        return predicted,{'cpu_gloo_fixture':True}
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(torch.cuda, 'current_device', return_value=0))
        for call,replacement in [('mem_get_info',lambda *a:(2**50,2**50)),('synchronize',lambda *a:None),('reset_peak_memory_stats',lambda *a:None),
            ('get_rng_state',lambda *a:torch.tensor([0],dtype=torch.uint8)),('set_rng_state',lambda *a:None)]:
            stack.enter_context(patch.object(torch.cuda,call,replacement))
        stack.enter_context(patch.object(z,'preflight',preflight))
        stack.enter_context(patch.object(z.CollectiveRollouts,'evaluate',evaluate))
        stack.enter_context(patch.object(z.CollectiveRollouts,'replicated_rollout',synthetic_rollout))
        original_load=deepspeed.DeepSpeedEngine.load_checkpoint
        def attest_loaded(engine,folder,tag=None,**options):
            loaded=original_load(engine,folder,tag=tag,**options)
            ckpt=Path(engine._get_zero_ckpt_name(str(folder),tag))
            native=torch.load(ckpt,map_location='cpu',weights_only=False)['optimizer_state_dict']
            impl=engine.optimizer
            saved=native['optimizer_state_dict']['state']
            for i,p in enumerate(impl.fp32_partitioned_groups_flat):
                assert torch.equal(p.data.cpu(),native['fp32_flat_groups'][i])
                assert torch.equal(impl.fp16_partitioned_groups_flat[i].cpu(),p.data.cpu().bfloat16())
                live=impl.optimizer.state[p]
                assert int(live['step'])==int(saved[i]['step'])
                for k in ('exp_avg','exp_avg_sq'):assert torch.equal(live[k].cpu(),saved[i][k])
            (Path(folder).parent/f'loaded-state-{rank}.json').write_text(json.dumps(dict(rank=rank,subgroups=len(saved),exact=['master','exp_avg','exp_avg_sq','BF16 weights','step']))+'\n')
            return loaded
        stack.enter_context(patch.object(deepspeed.DeepSpeedEngine,'load_checkpoint',attest_loaded))
        out=Path(os.environ['CONTROL_OUT'])
        stop_at=int(os.environ.get('STOP_AT','0'))
        resume=(out/'resume-zero3.json').is_file()
        step0=report(out)['step'] if resume else 0
        out.mkdir(parents=True,exist_ok=True)
        with patch('socket.gethostname',return_value=f'fixture-physical-{rank}'):
            mesh=z.Mesh(node_local_output=False)
        # A small threshold exercises grouping and per-tensor padding as the world changes.
        original_engine_config=z.engine_config
        def small_group(*a):
            config=original_engine_config(*a);config['zero_optimization']['sub_group_size']=4100;return config
        stack.enter_context(patch.object(z,'engine_config',small_group))
        result=z.run_locked(recipe,out,mesh,resume,'cpu',None)
        if rank==0:
            (out/'control-result.json').write_text(json.dumps({'events':events,'resumed':resume,'paused':(result or {}).get('event'),'world':mesh.world})+'\n')
    dist.destroy_process_group()
if __name__=='__main__':main()
