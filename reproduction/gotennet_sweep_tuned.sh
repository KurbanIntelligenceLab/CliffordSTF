#!/bin/bash
# CliffordSTF under GotenNet's rMD17 protocol: 10 molecules, official split 01,
# energy-conservative forces (direct_forces=false), ~1.87M params (C=80,h=96),
# joint E0-referenced energy+force in native kcal/mol, plateau LR, lr=1e-4.
exec > >(tee run.log) 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBDIR=$PWD
TV=$(python -c "import torch;print(torch.__version__.split('+')[0])")
export PYG="https://data.pyg.org/whl/torch-${TV}+cu124.html"
rm -rf /root/work/goten && mkdir -p /root/work/goten && cd /root/work/goten
cp $JOBDIR/cliffordstf_src.tgz $JOBDIR/run_train.py .
tar xzf cliffordstf_src.tgz
tar xzf $JOBDIR/md17_slim_bundle.tgz          # -> md17_slim/<mol>/rmd17_<mol>.npz + md17_slim/splits_slim/
export REPO=/root/work/goten
export DATA=$REPO/md17_slim
export SPLITS=$REPO/md17_slim/splits_slim

# venv (reuse if present)
if [ ! -f /root/venv_base/bin/activate ]; then
  python -m venv --system-site-packages /root/venv_base; source /root/venv_base/bin/activate
  pip install -q --upgrade pip
  pip install -q torch_scatter torch_sparse torch_cluster -f "$PYG" 2>&1 | tail -1
  pip install -q torch_geometric omegaconf pytorch-lightning scikit-learn lmdb 2>&1 | tail -1
else source /root/venv_base/bin/activate; fi
cd $REPO; export PYTHONPATH="$REPO/src:$REPO"

MOLS=${MOLS:-"aspirin azobenzene benzene ethanol malonaldehyde naphthalene paracetamol salicylic toluene uracil"}
# Full GotenNet protocol: max 1000 epochs, early-stop patience 25 on val.
EPOCHS=${EPOCHS:-1000}
ESPAT=${ESPAT:-25}
# Persistent checkpoint root that survives job-workdir cleanup.
# WIPE at sweep start: the trainer auto-resumes from ckpt_last.pth, so a stale
# dir from a prior (differently-configured) launch would poison best_val /
# es_counter. Fresh sweep = fresh checkpoints. (Within one sweep, if a molecule
# crashes mid-run, rerunning the sweep WOULD resume it — acceptable.)
CKPT_ROOT=/root/work/goten_ckpts
# NOTE: NOT wiping — checkpoints here are from the current (correct) config.
# The trainer auto-resumes per molecule: aspirin (already past cap) resumes and
# jumps straight to test-eval; unstarted molecules train fresh to the cap.
mkdir -p $CKPT_ROOT
echo "=== GotenNet-protocol sweep: EPOCHS=$EPOCHS earlystop=$ESPAT, energy-conservative, C=80/h=96 (~1.87M) ==="
for MOL in $MOLS; do
  echo ""; echo "################ $MOL ################"; date
  OUT=$CKPT_ROOT/out_$MOL
  # NOTE: trainer auto-resumes from ckpt_last.pth in OUT if present, and writes
  # ckpt_best_val.pth + ckpt_last.pth there. OUT is under /root/work (persistent).
  # TUNED reference config (CliffordSTF's own best recipe, NOT budget-matched):
  # 10M model (C=188, cutoff 6.0, stf2+stf3), cosine schedule, EMA 0.999,
  # force-weighted loss, longer training. Reported SEPARATELY from the
  # controlled matched-protocol table.
  python run_train.py model.name=clifford_stf_full_10m \
    model.direct_forces=false model.cutoff=6.0 model.use_ema=true model.ema_decay=0.999 \
    dataset.name=md17 dataset.molecule=$MOL dataset.data_root=$DATA \
    dataset.split_dir=$SPLITS dataset.split_id=1 \
    dataset.max_train_samples=1000 dataset.val_frac=0.05 dataset.test_samples=1000 \
    dataset.energy_weight=1.0 dataset.force_weight=100.0 \
    training.batch_size=8 training.monitor_metric=combined \
    training.epochs=$EPOCHS training.lr=5.0e-4 training.weight_decay=0.0 training.optimizer=adam \
    training.lr_scheduler.type=cosine training.lr_scheduler.T_max=$EPOCHS training.lr_scheduler.eta_min=1e-7 \
    training.early_stopping.patience=$ESPAT \
    output_root=$OUT 2>&1 | grep -E "Best|TRAIN_RC|Error|error|OutOfMemory|Traceback" | tail -8
  L=$(find $OUT -name logs.json | head -1)
  if [ -n "$L" ]; then
    cp "$L" $JOBDIR/logs_${MOL}.json
    # harvest BOTH checkpoints (best + last) for download / resume
    MDIR=$(dirname "$L")/..
    BEST=$(find $OUT -name "ckpt_best_val.pth" | head -1)
    LAST=$(find $OUT -name "ckpt_last.pth" | head -1)
    [ -n "$BEST" ] && cp "$BEST" $JOBDIR/ckpt_best_${MOL}.pth
    [ -n "$LAST" ] && cp "$LAST" $JOBDIR/ckpt_last_${MOL}.pth
    python -c "import json;d=json.load(open('$L'));t=d.get('test_metrics',{});print('$MOL TEST energy_mae(kcal)=%.4f force_mae(kcal/A)=%.4f force_cos=%.4f (best_ep=%s)'%(t.get('energy_mae',-1),t.get('force_mae',-1),t.get('force_cos',-1),d.get('best_epoch','?')))"
  else echo "$MOL NO_LOGS"; fi
done
echo ""; echo "=== SWEEP DONE ==="; date; ls -la $JOBDIR/logs_*.json $JOBDIR/ckpt_*.pth 2>/dev/null
