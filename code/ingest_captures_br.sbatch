#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --job-name=ingest_cap_br
#SBATCH --output=<scratch_root>/logs/ingest_cap_br_%j.out
# Phone captures (ingest_captures.py): base model run -> RBA-select decision-free (refine_ba.py --decision select --lr_thresh inf
# --regions 3) -> rba_apply.py (frozen region rule, tau 5000, lam_max 0.3) -> table. Env: BATCH (folder under $S/captures),
# MODELS (names joined by +, default vggt; VGGT runs on the square AND the non-square variant, other models on the square one), P (RBA processes).
# usage: sbatch --export=ALL,BATCH=<name>[,MODELS=vggt+pi3][,P=4] ingest_captures.sbatch
# Big Red copy of ingest_captures.sbatch (A100, pinned; no Quartz overlay). Same commands below.
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); echo "$GPU $(hostname)"
[[ "$GPU" == *A100* ]] || { echo "pinned to A100, got $GPU"; exit 3; }
R=<project_root>; S=<scratch_root>; B=$S/captures/$BATCH
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=$S/torch_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $S/code_src
PY=$R/envs/3d/bin/python; P=${P:-4}; CKPT=$R/ops/ckpt/vggt_base_full.pt
IFS=+ read -ra ML <<< "${MODELS:-vggt}"
echo "batch $BATCH: $(wc -l < $B/lists/sq.txt) clips, models ${ML[*]}"
for m in "${ML[@]}"; do
  for v in sq ns; do
    [ "$v" = ns ] && [ "$m" != vggt ] && continue
    L=$B/lists/$v.txt; O=$B/out/$m/$v; mkdir -p $O
    if [ "$v" = sq ]; then
      CK=""; [ "$m" = vggt ] && CK="--ckpt $CKPT"
      $PY run_models.py --model $m $CK --seq_list $L --out_root $O/base --skip_existing > $O/run_models.log 2>&1 || { tail -20 $O/run_models.log; exit 1; }
    else
      $PY run_models_ns.py --ckpt $CKPT --seq_list $L --out_root $O/base --skip_existing > $O/run_models.log 2>&1 || { tail -20 $O/run_models.log; exit 1; }
    fi
    echo "$m $v base npz: $(ls $O/base/$m | wc -l)"
    pids=()
    for k in $(seq 0 $((P - 1))); do
      $PY refine_ba.py --seq_list $L --in_root $O/base --model $m --out_root $O/rba_raw --out_model $m \
        --shard $k --n_shards $P --skip_existing --log_every 1 --decision select --lr_thresh inf --regions 3 > $O/refine_ba_p$k.log 2>&1 &
      pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    echo "$m $v rba npz: $(ls $O/rba_raw/$m | wc -l) rc=$rc"
    pids=()
    for k in $(seq 0 $((P - 1))); do
      $PY rba_apply.py --rule region --tau 5000 --lam_max 0.3 --in_dir $O/rba_raw/$m --out_dir $O/final/$m --shard $k --n_shards $P > $O/rba_apply_p$k.log 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait $p; done
  done
done
$PY ingest_captures.py table --batch_dir $B --models "${MODELS:-vggt}"
echo DONE
