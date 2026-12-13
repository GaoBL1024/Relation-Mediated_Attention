from mmaudio.utils.dist_utils import global_rank
import logging
import os
import json
import time
import statistics
import math
import random
from datetime import timedelta
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as distributed
from hydra import compose
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.distributed.elastic.multiprocessing.errors import record

from mmaudio.data.data_setup import setup_training_datasets, setup_val_datasets
from mmaudio.model.sequence_config import CONFIG_16K, CONFIG_44K
from mmaudio.runner import Runner
from mmaudio.sample import sample
from mmaudio.utils.dist_utils import info_if_rank_zero, local_rank, world_size
from mmaudio.utils.logger import TensorboardLogger
from mmaudio.utils.synthesize_ema import synthesize_ema

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

log = logging.getLogger()


def distributed_setup():
    distributed.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    log.info(f'Initialized: local_rank={local_rank}, world_size={world_size}')
    return local_rank, world_size


@record
@hydra.main(version_base='1.3.2', config_path='config', config_name='train_config.yaml')
def train(cfg: DictConfig):
    # initial setup
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    distributed_setup()
    num_gpus = world_size
    run_dir = HydraConfig.get().run.dir

    # compose early such that it does not rely on future hard disk reading
    eval_cfg = compose('eval_config', overrides=[f'exp_id={cfg.exp_id}'])
    with open_dict(eval_cfg):
        eval_cfg.model = cfg.model
        eval_cfg.data = cfg.data
        eval_cfg.delta = cfg.delta
        eval_cfg.compile = cfg.compile
        eval_cfg.num_workers = cfg.num_workers

    # patch data dim
    if cfg.model.endswith('16k'):
        seq_cfg = CONFIG_16K
    elif cfg.model.endswith('44k'):
        seq_cfg = CONFIG_44K
    else:
        raise ValueError(f'Unknown model: {cfg.model}')
    with open_dict(cfg):
        cfg.data_dim.latent_seq_len = seq_cfg.latent_seq_len
        cfg.data_dim.clip_seq_len = seq_cfg.clip_seq_len
        cfg.data_dim.sync_seq_len = seq_cfg.sync_seq_len

    # wrap python logger with a tensorboard logger
    log = TensorboardLogger(cfg.exp_id,
                            run_dir,
                            logging.getLogger(),
                            is_rank0=(global_rank == 0),
                            enable_email=cfg.enable_email and not cfg.debug)

    info_if_rank_zero(log, f'All configuration: {cfg}')
    info_if_rank_zero(log, f'Number of GPUs detected: {num_gpus}')

    # number of dataloader workers
    info_if_rank_zero(log, f'Number of dataloader workers (per GPU): {cfg.num_workers}')

    # Set seeds to ensure the same initialization
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    # setting up configurations
    info_if_rank_zero(log, f'Training configuration: {cfg}')
    if cfg.batch_size % num_gpus:
        raise ValueError("Global batch size must be divisible by WORLD_SIZE")
    cfg.batch_size //= num_gpus
    info_if_rank_zero(log, f'Batch size (per GPU): {cfg.batch_size}')

    # determine time to change max skip
    total_iterations = cfg['num_iterations']

    # setup datasets
    dataset, sampler, loader = setup_training_datasets(cfg)
    info_if_rank_zero(log, f'Number of training samples: {len(dataset)}')
    info_if_rank_zero(log, f'Number of training batches: {len(loader)}')

    val_dataset, val_loader, eval_loader = setup_val_datasets(cfg)
    info_if_rank_zero(log, f'Number of val samples: {len(val_dataset)}')
    val_cfg = cfg.data.ExtractedVGG_val

    # compute and set mean and std
    latent_mean, latent_std = dataset.compute_latent_stats()

    # construct the trainer
    trainer = Runner(cfg,
                     log=log,
                     run_path=run_dir,
                     for_training=True,
                     latent_mean=latent_mean,
                     latent_std=latent_std).enter_train()
    eval_rng_clone = trainer.rng.graphsafe_get_state()

    if os.environ.get('MMAUDIO_FORMAL_RUN') == '1' and global_rank == 0:
        import hashlib
        backbone_hash = hashlib.sha256()
        backbone_count = delta_count = 0
        for name, value in trainer.network.module.state_dict().items():
            if '.delta_attention.' not in name:
                backbone_hash.update(name.encode())
                backbone_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
        for name, value in trainer.network.module.named_parameters():
            if '.delta_attention.' in name:
                delta_count += value.numel()
            else:
                backbone_count += value.numel()
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        proof = {'seed': cfg.seed, 'backbone_initial_sha256': backbone_hash.hexdigest(),
                 'backbone_parameters': backbone_count, 'delta_parameters': delta_count}
        proof_path = Path(run_dir) / 'initialization.json'
        if proof_path.exists() and json.loads(proof_path.read_text()) != proof:
            raise RuntimeError('Formal initialization changed on resume')
        proof_path.write_text(json.dumps(proof, indent=2))

    # load previous checkpoint if needed
    if cfg['checkpoint'] is not None:
        curr_iter = trainer.load_checkpoint(cfg['checkpoint'])
        cfg['checkpoint'] = None
        info_if_rank_zero(log, 'Model checkpoint loaded!')
    else:
        # if run_dir exists, load the latest checkpoint
        checkpoint = trainer.get_latest_checkpoint_path()
        if checkpoint is not None:
            curr_iter = trainer.load_checkpoint(checkpoint)
            info_if_rank_zero(log, 'Latest checkpoint loaded!')
        else:
            # load previous network weights if needed
            curr_iter = 0
            if cfg['weights'] is not None:
                info_if_rank_zero(log, 'Loading weights from the disk')
                trainer.load_weights(cfg['weights'])
                cfg['weights'] = None

    # determine max epoch
    total_epoch = math.ceil(total_iterations / len(loader))
    current_epoch = curr_iter // len(loader)
    info_if_rank_zero(log, f'We will approximately use {total_epoch} epochs.')

    # Store architecture alongside weights for strict reconstruction at inference.
    if global_rank == 0:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / 'resolved_config.json').write_text(
            json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    timing_samples = []
    timed = cfg.get('profile_duration_seconds', 0) > 0
    if timed and not cfg.get('profile_steps', False):
        raise ValueError('Timed profiling requires profile_steps=true')
    from pipeline.timed_profile import TimedProfile, window_report
    control = TimedProfile(cfg.profile_warmup,cfg.profile_settle_seconds,cfg.profile_duration_seconds) if timed else None
    phase_tensor = torch.zeros(1,dtype=torch.int32,device='cuda') if timed else None
    phase=0;timed_done=False;measurement_start=None;measurement_end=None;step_offsets=[]
    final_save_seconds=0.0
    if timed:trainer.log.profile_deadline=None
    benchmark_start = time.perf_counter()
    profile_reset = False
    resume_skip = curr_iter % len(loader)
    # training loop
    try:
        # Need this to select random bases in different workers
        np.random.seed(np.random.randint(2**30 - 1) + global_rank * 1000)
        while curr_iter < total_iterations and not timed_done:
            # Crucial for randomness!
            sampler.set_epoch(current_epoch)
            current_epoch += 1
            log.debug(f'Current epoch: {current_epoch}')

            trainer.enter_train()
            trainer.log.data_timer.start()
            batch_clock = time.perf_counter()
            for batch_index, data in enumerate(loader):
                if batch_index < resume_skip:
                    batch_clock = time.perf_counter()
                    continue
                trainer.train_pass(data, curr_iter)
                if cfg.get('profile_steps', False):
                    torch.cuda.synchronize()
                    if not timed and not profile_reset and curr_iter >= cfg.get('profile_warmup', 20):
                        torch.cuda.reset_peak_memory_stats()
                        profile_reset = True
                    if (timed and phase==1) or (not timed and curr_iter >= cfg.get('profile_warmup', 20)):
                        timing_samples.append(time.perf_counter() - batch_clock)
                        if timed:step_offsets.append(time.perf_counter()-measurement_start)

                if (curr_iter + 1) % cfg.val_interval == 0:
                    # swap into a eval rng state, i.e., use the same seed for every validation pass
                    train_rng_snapshot = trainer.rng.graphsafe_get_state()
                    trainer.rng.graphsafe_set_state(eval_rng_clone)
                    info_if_rank_zero(log, f'Iteration {curr_iter}: validating')
                    for data in val_loader:
                        trainer.validation_pass(data, curr_iter)
                    distributed.barrier()
                    trainer.val_integrator.finalize('val', curr_iter, ignore_timer=True)
                    trainer.rng.graphsafe_set_state(train_rng_snapshot)

                if (curr_iter + 1) % cfg.eval_interval == 0:
                    save_eval = (curr_iter + 1) % cfg.save_eval_interval == 0
                    train_rng_snapshot = trainer.rng.graphsafe_get_state()
                    trainer.rng.graphsafe_set_state(eval_rng_clone)
                    info_if_rank_zero(log, f'Iteration {curr_iter}: validating')
                    for data in eval_loader:
                        audio_path = trainer.inference_pass(data,
                                                            curr_iter,
                                                            val_cfg,
                                                            save_eval=save_eval)
                    distributed.barrier()
                    trainer.rng.graphsafe_set_state(train_rng_snapshot)
                    trainer.eval(audio_path, curr_iter, val_cfg)

                batch_clock = time.perf_counter()
                curr_iter += 1

                if timed and curr_iter % cfg.profile_control_interval == 0:
                    if global_rank==0:phase_tensor.fill_(control.update(curr_iter,time.perf_counter()))
                    distributed.broadcast(phase_tensor,src=0)
                    new_phase=int(phase_tensor.item())
                    if new_phase==1 and phase==0:
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        measurement_start=time.perf_counter();batch_clock=measurement_start
                        trainer.log.profile_deadline=measurement_start+cfg.profile_duration_seconds
                        info_if_rank_zero(log,f'STABLE_MEASUREMENT_STARTED: target {cfg.profile_duration_seconds}s; iteration cap is not the stopping target')
                    if new_phase==2:
                        measurement_end=time.perf_counter();timed_done=True
                        info_if_rank_zero(log,f'STABLE_MEASUREMENT_COMPLETED: {measurement_end-measurement_start:.3f}s, {len(timing_samples)} measured steps')
                    phase=new_phase

                if curr_iter >= total_iterations or timed_done:
                    break
            resume_skip = 0
        if timed and not timed_done:
            raise RuntimeError('Iteration safety cap reached before the requested measurement duration')
    except Exception as e:
        log.error(f'Error occurred at iteration {curr_iter}!')
        log.critical(e.message if hasattr(e, 'message') else str(e))
        # Notify sibling node launchers before torchrun/NCCL teardown can hang.
        if os.environ.get('MMAUDIO_FAILURE_DIR'):
            from pipeline.io_safety import atomic_json
            atomic_json(Path(os.environ['MMAUDIO_FAILURE_DIR']) / f'rank-{global_rank}.failed.json',
                        {'rank': global_rank, 'iteration': curr_iter, 'error': repr(e), 'time': time.time()})
        raise
    else:
        # Never overwrite a known-good resume point with a partially failed step.
        if not cfg.debug:
            save_start=time.perf_counter()
            trainer.save_checkpoint(curr_iter)
            trainer.save_weights(curr_iter)
            final_save_seconds=time.perf_counter()-save_start

    if cfg.get('profile_steps', False):
        rows = [None] * world_size
        distributed.all_gather_object(
            rows,
            dict(rank=global_rank,
                 seconds=timing_samples,
                 elapsed=time.perf_counter()-benchmark_start,
                 measurement_seconds=(measurement_end-measurement_start) if timed else None,
                 step_end_offsets=step_offsets,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        if global_rank == 0:
            if len({len(row['seconds']) for row in rows})!=1:
                raise RuntimeError('Ranks disagree on measured step count')
            per_step = [max(values) for values in zip(*(row['seconds'] for row in rows))]
            ordered = sorted(per_step)
            percentile = lambda q: ordered[min(round(q * (len(ordered) - 1)), len(ordered) - 1)] if ordered else None
            mean_step = statistics.mean(per_step) if per_step else None
            summary = dict(world_size=world_size, measured_steps=len(per_step),
                           global_batch_size=cfg.batch_size*world_size,
                           mean_step_seconds=mean_step,
                           median_step_seconds=statistics.median(per_step) if per_step else None,
                           p90_step_seconds=percentile(.90),
                           p95_step_seconds=percentile(.95),
                           min_step_seconds=min(per_step) if per_step else None,
                           max_step_seconds=max(per_step) if per_step else None,
                           samples_per_second=(cfg.batch_size*world_size/mean_step
                                               if mean_step else None),
                           max_peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in rows),
                           max_peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in rows),
                           run_seconds=max(row['elapsed'] for row in rows), ranks=rows)
            if timed:
                elapsed=max(row['measurement_seconds'] for row in rows)
                summary.update(profile_kind='wall_clock_steady_training',requested_seconds=cfg.profile_duration_seconds,
                               measurement_seconds=elapsed,completed_training_steps=curr_iter,
                               warmup_steps=curr_iter-len(per_step),settle_seconds=cfg.profile_settle_seconds,
                               samples_per_second=len(per_step)*cfg.batch_size*world_size/elapsed,
                               effective_step_seconds=elapsed/len(per_step),final_save_seconds=final_save_seconds,
                               **window_report(rows[0]['step_end_offsets'],rows[0]['measurement_seconds'],cfg.batch_size*world_size))
            (Path(run_dir) / 'throughput.json').write_text(json.dumps(summary, indent=2))
    if cfg.get('skip_final_eval', False):
        distributed.barrier()
        distributed.destroy_process_group()
        return

    # Inference pass
    del trainer
    torch.cuda.empty_cache()

    # Synthesize EMA
    if global_rank == 0:
        log.info(f'Synthesizing EMA with sigma={cfg.ema.default_output_sigma}')
        ema_sigma = cfg.ema.default_output_sigma
        state_dict = synthesize_ema(cfg, ema_sigma, step=None)
        save_dir = Path(run_dir) / f'{cfg.exp_id}_ema_final.pth'
        torch.save(state_dict, save_dir)
        log.info(f'Synthesized EMA saved to {save_dir}!')
    distributed.barrier()

    log.info(f'Evaluation: {eval_cfg}')
    sample(eval_cfg)

    # clean-up
    log.complete()
    distributed.barrier()
    distributed.destroy_process_group()


if __name__ == '__main__':
    train()
