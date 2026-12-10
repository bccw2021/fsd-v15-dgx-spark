"""Local video, fresh RGB-to-depth/trajectory/video inference with wall-clock playback.

The source is recorded comma2k19 video. No feature, latent, depth, trajectory or
generated-image cache is consumed. Two trained branches share DepthPro2 weights,
but retain their different native image/history encoding contracts. This is a
demonstration, not a new held-out evaluation or a vehicle control interface.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def write_jpeg(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(tmp, format='JPEG', quality=88)
    os.replace(tmp, path)


def select_histories(observations):
    """Exact raw indices, never cross a gap or duplicate/pad missing history."""
    if not observations:
        return None
    by_index = {r['frame_index']: r for r in observations}
    end = observations[-1]['frame_index']
    video_indices = [end-6, end-4, end-2, end]
    driver_indices = [end-30, end-20, end-10, end]
    if not all(i in by_index for i in video_indices + driver_indices):
        return None
    video, driver = ([by_index[i] for i in indices] for indices in (video_indices, driver_indices))
    for key in ('epoch','route'):
        identities = {r.get(key) for r in video+driver}
        if len(identities)>1:
            return None
    for frames, lo, hi in ((video, .08, .12), (driver, .45, .55)):
        dt = np.diff([r['timestamp_s'] for r in frames])
        if not np.all((dt >= lo) & (dt <= hi)):
            return None
        for row in frames:
            if not -1e-6 <= row['timestamp_s'] - row['speed_timestamp_s'] <= .100001:
                raise ValueError('Future or stale CAN cannot enter online inference')
    return video, driver


class ReplayBuffer:
    def __init__(self, run, clip):
        self.run, self.clip = Path(run), clip
        self.lock = threading.Lock()
        self.buffer = deque(maxlen=100)
        self.epoch = 0
        self.paused = False
        self.metadata = {}
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name='recorded-road-clock')

    def start(self):
        self.thread.start()

    def control(self, action, clip=None):
        with self.lock:
            if action in ('restart', 'select'):
                if clip is not None:
                    if clip not in ('day', 'night'):
                        raise ValueError('Unknown clip')
                    self.clip = clip
                self.epoch += 1
                self.buffer.clear()
                self.error = None
            if action == 'pause':
                self.paused = True
            elif action in ('resume', 'restart', 'select'):
                self.paused = False

    def snapshot(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            histories = None if self.paused else select_histories(list(self.buffer))
            return self.epoch, self.clip, dict(self.metadata), histories

    def current_epoch(self):
        with self.lock:
            return self.epoch

    def _loop(self):
        from miniworld_online_source import RoadReplay
        source = None
        try:
            while not self.stop.is_set():
                with self.lock:
                    epoch, clip = self.epoch, self.clip
                    self.buffer.clear()
                source = RoadReplay(clip=clip)
                with self.lock:
                    self.metadata = dict(source.metadata)
                write_json(self.run/('source-'+clip+'.json'),source.metadata)
                anchor, first_stamp = time.monotonic(), None
                for _ in range(100000):
                    if self.stop.is_set() or epoch != self.current_epoch():
                        break
                    try:
                        obs = source.next_observation()
                    except StopIteration:
                        with self.lock:
                            if epoch == self.epoch:
                                self.epoch += 1
                                self.buffer.clear()
                        break
                    if first_stamp is None:
                        first_stamp = obs['timestamp_s']
                    due = anchor + obs['timestamp_s'] - first_stamp
                    while not self.stop.is_set() and epoch == self.current_epoch():
                        with self.lock:
                            paused = self.paused
                        if paused:
                            before = time.monotonic()
                            self.stop.wait(.05)
                            delay = time.monotonic()-before
                            anchor += delay
                            due += delay
                        elif time.monotonic() < due:
                            self.stop.wait(min(.025, due-time.monotonic()))
                        else:
                            break
                    if self.stop.is_set() or epoch != self.current_epoch():
                        break
                    obs = dict(obs, captured_at_unix=time.time(), epoch=epoch)
                    with self.lock:
                        if epoch != self.epoch:
                            break
                        self.buffer.append(obs)
                    write_jpeg(self.run/'public/live-input.jpg', obs['rgb'])
                    write_json(self.run/'capture.json', {
                        'clip':clip, 'epoch':epoch, 'frame_index':obs['frame_index'],
                        'source_timestamp_s':obs['timestamp_s'], 'source_elapsed_s':obs['source_elapsed_s'],
                        'captured_at_unix':obs['captured_at_unix'], 'image':'live-input.jpg',
                        'playback_rate':1., 'source':'Recorded video decoded on demand',
                        'speed_mps':obs['speed_mps'], 'paused':False})
                source.close()
                source = None
        except Exception as error:
            with self.lock:
                self.error = f'{type(error).__name__}: {error}'
        finally:
            if source is not None:
                source.close()


def depth_preview(depth):
    """Fixed 0..80m display scale, invalid values black; never per-frame stretching."""
    a = np.asarray(depth)
    valid = np.isfinite(a) & (a > 0)
    t = np.clip(np.nan_to_num(a, nan=80, posinf=80, neginf=80)/80., 0, 1)
    # Near warm, distant blue. Display only, not an independent depth validation.
    rgb = np.stack((255*(1-t), 200*(1-np.abs(2*t-1)), 255*t), axis=-1)
    rgb[~valid] = 0
    return rgb.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'runs/miniworld-online-20261208')
    parser.add_argument('--clip', choices=('day','night'), default='day')
    parser.add_argument('--max-outputs', type=int, default=0, help='0 keeps the local demo running')
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run/'public').mkdir(exist_ok=True)
    import fcntl
    lockfile = (run/'worker.lock').open('a')
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = threading.Event()
    status_lock = threading.Lock()
    status = {'state':'loading','message':'正在加载完整推理链路', 'container_pid':os.getpid(),
        'source_kind':'recorded_video_online_inference','shared_weights':True,'shared_features':False,
        'vehicle_control':False,'jointly_trained':False}
    def update(state, message, **extra):
        with status_lock:
            status.update(state=state, message=message, **extra)
        print(json.dumps({'state':state,'message':message,**extra}, ensure_ascii=False), flush=True)
    def heartbeat():
        while not stop.is_set():
            with status_lock:
                value = dict(status, heartbeat_unix=time.time())
            write_json(run/'status.json',value)
            stop.wait(.5)
    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    signal.signal(signal.SIGTERM, lambda *_:stop.set())
    signal.signal(signal.SIGINT, lambda *_:stop.set())
    replay = None
    try:
        # The original road head used the local NavDP environment's scheduler.
        # Append its packages; keep the video's existing Torch/depth environment
        # first. No installation, download or replacement of either environment.
        navdp_site = ROOT/'.venvs/navdp/lib/python3.12/site-packages'
        if navdp_site.is_dir():
            sys.path.append(str(navdp_site))
        import torch
        from miniworld_runtime import setup, load_model, sha256, VAE, environment
        from miniworld_conditioned import inject_uve_conditioner
        from miniworld_lora import inject_attention_lora
        from miniworld_compiled_residual_forward import compiled_residual_forward
        from miniworld_partitioned_residual_inference import generate_partitioned_residual
        from miniworld_causal_warm_start import encode_observed_static_prior
        from miniworld_motion_condition import condition_for_motion
        from depthpro2_streaming_uve import StreamingDepthPro2UVE
        from miniworld_live_driver import LiveRoadDriver
        from benchmark_miniworld_decoder_precision import fresh_vae, CASES
        from benchmark_miniworld_decoder_rms_compile import fused_rms_silu
        from benchmark_miniworld_fast_residual import COMPILE_SETTINGS
        import torch._inductor.config as inductor
        if os.getenv('PYTHONHASHSEED') != '17' or not inductor.deterministic:
            raise ValueError('Launch with PYTHONHASHSEED=17 TORCHINDUCTOR_DETERMINISTIC=1')
        setup()
        from miniworld.vae.wan22_vae import Wan2_2_VAE
        frozen = ROOT/'runs/miniworld-optimize-20261207'
        recipe = json.loads((frozen/'sealed-final-recipe-deterministic.json').read_text())
        for name, digest in recipe['source_sha256'].items():
            if sha256(ROOT/name) != digest:
                raise ValueError('Frozen inference source changed: '+name)
        checkpoint = ROOT/recipe['candidate']['path']
        if sha256(checkpoint) != recipe['candidate']['sha256']:
            raise ValueError('Selected video weights changed')
        model, model_info = load_model(frames=3, height=256, width=448, checkpointing=False)
        adapter = inject_uve_conditioner(model)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        lcfg = state['lora_configuration']
        lora = inject_attention_lora(model, rank=lcfg['rank'], alpha=lcfg['alpha'])
        if lora.configuration() != lcfg:
            raise ValueError('LoRA identity mismatch')
        adapter.load_state_dict(state['adapter'],strict=True)
        lora.load_state_dict(state['lora'],strict=True)
        model.eval().requires_grad_(False)
        del state
        update('loading','正在加载实时视觉编码器与驾驶分支')
        uve = StreamingDepthPro2UVE(window=4,max_gap_s=.2)
        driver = LiveRoadDriver(depth_model=uve.model,device='cuda')
        update('loading','正在加载原精度编码器与加速视频解码器')
        vae = Wan2_2_VAE(vae_pth=str(VAE),dtype=torch.float32,device='cuda')
        vae.model.eval().requires_grad_(False)
        decoder, decoder_info = fresh_vae(Wan2_2_VAE,CASES[2],'cuda')
        engine = SimpleNamespace(model=model,vae=vae)
        replay = ReplayBuffer(run,args.clip)
        replay.start()
        write_json(run/'launch.json',{'schema':'miniworld-online-launch-v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'command':shlex.join([sys.executable,*sys.argv]),'environment':environment(),
            'candidate':recipe['candidate'],'frozen_recipe_sha256':sha256(frozen/'sealed-final-recipe-deterministic.json'),
            'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in
                (Path(__file__),ROOT/'scripts/miniworld_online_source.py',ROOT/'scripts/miniworld_live_driver.py')},
            'uve':uve.signature(),'driver':driver.identity,
            'decoder':decoder_info,'model':model_info,'inductor_deterministic':bool(inductor.deterministic),
            'prior_inputs':'Nine copies of current observed RGB; independent one-frame seed',
            'feature_cache_read':False,'generated_cache_read':False,'future_labels_read':False,
            'scope':'Recorded video online dual-branch inference. Shared encoder weights, native separate feature streams. No new quality generalization or full real-time claim.'})
        sequence = 0
        last_key = None
        nonce = None
        warmups = 0
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(torch._dynamo.config.patch(**COMPILE_SETTINGS))
            stack.enter_context(fused_rms_silu(decoder.model))
            compiled = stack.enter_context(compiled_residual_forward(model.net))
            while not stop.is_set():
                cp = run/'control.json'
                if cp.exists():
                    control = json.loads(cp.read_text())
                    if control.get('nonce') != nonce:
                        nonce = control.get('nonce')
                        replay.control(control['action'],control.get('clip'))
                        if control['action'] == 'pause':
                            update('paused','已暂停道路输入与新推理',control_nonce=nonce)
                        else:
                            update('running' if warmups>=2 else 'warming','正在等待完整历史帧',control_nonce=nonce)
                epoch, clip, metadata, histories = replay.snapshot()
                if histories is None:
                    stop.wait(.05)
                    continue
                video, driver_frames = histories
                key = (epoch,video[-1]['frame_index'])
                if key == last_key:
                    stop.wait(.025)
                    continue
                last_key = key
                warm = warmups < 2
                update('warming' if warm else 'running',
                    '首次编译与完整链路预热，耗时单列' if warm else '从当前道路图像重新推理两个分支',
                    clip=clip,source_frame=video[-1]['frame_index'],sequence=sequence)
                torch.cuda.synchronize()
                began = time.perf_counter()
                sid = f'online-{clip}-{epoch}-{video[-1]["frame_index"]}'
                uve.reset(sid)
                features=[]
                for row in video:
                    out=uve.step(row['rgb'],row['timestamp_s'],sid,float(row['intrinsic'][0,0]))
                    features.append(out['features'].detach().cpu().float())
                depth = out['depth_m'].detach().float().cpu().numpy()
                torch.cuda.synchronize()
                uve_seconds=time.perf_counter()-began
                current=torch.from_numpy(video[-1]['rgb'].copy())
                segment_start=time.perf_counter()
                with torch.autocast('cuda',enabled=False):
                    seed=vae.encode(current.cuda().permute(2,0,1)[None,:,None].float()/127.5-1.)
                    prior, prior_info=encode_observed_static_prior(vae,current)
                torch.cuda.synchronize()
                seed_prior_seconds=time.perf_counter()-segment_start
                source={'sample_id':sid,'route':metadata['route'],'recording_day':metadata['recording_day'],
                    'split':'val','partition':'dev','eval_partition':'dev',
                    'cutoff_timestamp_s':video[-1]['timestamp_s'],
                    'history_timestamp_s':torch.tensor([v['timestamp_s'] for v in video],dtype=torch.float64),
                    'history_speed_timestamp_s':torch.tensor([v['speed_timestamp_s'] for v in video],dtype=torch.float64),
                    'history_speed_mps':torch.tensor([v['speed_mps'] for v in video],dtype=torch.float64),
                    'intrinsic':torch.tensor(video[-1]['intrinsic'],dtype=torch.float32),
                    'initial_latent':seed.detach().cpu().float(),'uve_features':torch.stack(features)}
                segment_start=time.perf_counter()
                condition,_=condition_for_motion(source,rollout_frames=3,fps=10.,units_per_meter=.01)
                torch.cuda.synchronize()
                condition_seconds=time.perf_counter()-segment_start
                segment_start=time.perf_counter()
                driver_output,driver_timing=driver.predict(
                    history_rgb=np.stack([v['driver_rgb'] for v in driver_frames]),
                    timestamps=np.array([v['timestamp_s'] for v in driver_frames],dtype=np.float64),
                    speed_mps=np.array([v['speed_mps'] for v in driver_frames]),
                    speed_timestamps=np.array([v['speed_timestamp_s'] for v in driver_frames],dtype=np.float64),seed=17)
                torch.cuda.synchronize()
                driver_seconds=time.perf_counter()-segment_start
                segment_start=time.perf_counter()
                prediction,latents,timing=generate_partitioned_residual(engine,source,condition,prior,
                    decoder_vae=decoder,partition='dev',allowed_ids={sid})
                torch.cuda.synchronize()
                generation_call_seconds=time.perf_counter()-segment_start
                compute_seconds=time.perf_counter()-began
                if warm:
                    warmups+=1
                    with (run/'warmups.jsonl').open('a') as f:
                        f.write(json.dumps({'warmup':warmups,'full_chain_seconds':compute_seconds,
                            'generation_seconds':timing['generation_seconds'],'uve_seconds':uve_seconds,
                            'seed_prior_seconds':seed_prior_seconds,'driver_seconds':driver_seconds})+'\n')
                    if warmups==2:
                        replay.control('restart',clip)
                        update('running','预热完成，原视频从头以1×速度播放')
                    continue
                # A source switch invalidates in-flight results; never publish across scenes.
                if replay.current_epoch()!=epoch:
                    continue
                sequence+=1
                segment_start=time.perf_counter()
                public=run/'public'/f'result-{sequence:06d}'
                write_jpeg(public/'input.jpg',video[-1]['rgb'])
                write_jpeg(public/'depth.jpg',depth_preview(depth))
                frame_paths=[]
                for i,frame in enumerate(prediction):
                    file=public/f'prediction-{i:02d}.jpg'
                    write_jpeg(file,frame)
                    frame_paths.append(str(file.relative_to(run/'public')))
                postprocess_seconds=time.perf_counter()-segment_start
                total=time.perf_counter()-began
                produced=time.time()
                latest={'sequence':sequence,'epoch':epoch,'clip':clip,'frame_index':video[-1]['frame_index'],
                    'source_timestamp_s':video[-1]['timestamp_s'],'source_elapsed_s':video[-1]['source_elapsed_s'],
                    'input_captured_at_unix':video[-1]['captured_at_unix'],'produced_at_unix':produced,
                    'source_age_at_publish_seconds':produced-video[-1]['captured_at_unix'],
                    'input_image':str((public/'input.jpg').relative_to(run/'public')),
                    'depth_image':str((public/'depth.jpg').relative_to(run/'public')),
                    'depth_scale_m':[0,80],'prediction_frames':frame_paths,
                    'prediction_fps':10,'prediction_horizon_seconds':.8,'driver':driver_output,
                    'speed_mps':video[-1]['speed_mps'],
                    'timing':{**driver_timing,'uve_seconds':uve_seconds,'seed_prior_seconds':seed_prior_seconds,
                        'condition_seconds':condition_seconds,'driver_seconds':driver_seconds,
                        'generation_seconds':timing['generation_seconds'],'model_seconds':timing['model_seconds'],
                        'decode_seconds':timing['decode_seconds'],'generation_call_seconds':generation_call_seconds,
                        'postprocess_seconds':postprocess_seconds,'end_to_end_seconds':total},
                    'full_chain_below_video_horizon':total<.8,'shared_weights':True,'shared_features':False,
                    'fresh_encoding':True,'precomputed_outputs_used':False,'input_clock_rate':1.,
                    'latency_scope':'History snapshot to CPU JPEGs ready, including fresh UVE, seed/prior, native driver, generation and decode; browser fetch/render and initial history acquisition excluded',
                    'dropped_input_frames_policy':'Choose newest complete history after each inference; never accumulate inference queue',
                    'history_frame_indices':[v['frame_index'] for v in video],
                    'driver_history_frame_indices':[v['frame_index'] for v in driver_frames]}
                write_json(run/'latest.json',latest)
                with (run/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(latest,ensure_ascii=False)+'\n')
                print(json.dumps({'sequence':sequence,'clip':clip,'source_elapsed_s':latest['source_elapsed_s'],
                    'end_to_end_seconds':total,'generation_seconds':timing['generation_seconds']},ensure_ascii=False),flush=True)
                # Retain ~120 rendered results; this deletes only this worker's own display cache.
                stale=run/'public'/f'result-{sequence-120:06d}'
                if sequence>120 and stale.is_dir():
                    for file in stale.iterdir():
                        if file.is_file() and file.suffix=='.jpg':
                            file.unlink()
                    stale.rmdir()
                if args.max_outputs and sequence>=args.max_outputs:
                    break
        update('stopped','在线推理已停止',sequence=sequence)
    except Exception as error:
        update('error',f'{type(error).__name__}: {error}')
        write_json(run/'failure.json',{'type':type(error).__name__,'error':str(error),'time_unix':time.time()})
        raise
    finally:
        if replay is not None:
            replay.stop.set()
            replay.thread.join(timeout=2)
        stop.set()
        hb.join(timeout=2)
        with status_lock:
            write_json(run/'status.json',dict(status,heartbeat_unix=time.time()))


if __name__=='__main__':
    main()
