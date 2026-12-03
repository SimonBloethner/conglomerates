#!/bin/bash
#SBATCH --job-name=c44_sync
#SBATCH --output=logs/c44_sync_%j.out
#SBATCH --partition=normal
#SBATCH --time=03:00:00
#SBATCH --mem=1G
# C44: copy the 110 result pickles and the 27 traces to /groups (dd oflag=sync: buffered writes > 1 MiB to /groups
# fail) and verify by md5. Usage: sbatch --dependency=afterok:<runs>:<traces> sync_c44.sh
cd "$SLURM_SUBMIT_DIR"
G=/groups/m-larch/bt307958/IOxEE_c44
ok=0
for d in pilot_c/results_c44 pilot_d/results_c44 pilot_d/traces_c44; do
    mkdir -p "$G/$d"
    for f in "$d"/*; do
        dd if="$f" of="$G/$d/$(basename "$f")" bs=64k oflag=sync status=none
    done
    (cd "$d" && md5sum *) > /tmp/c44_src_$$.md5
    (cd "$G/$d" && md5sum *) > /tmp/c44_dst_$$.md5
    if cmp -s /tmp/c44_src_$$.md5 /tmp/c44_dst_$$.md5; then echo "SYNC OK $d: $(wc -l < /tmp/c44_src_$$.md5) files"
    else echo "SYNC MISMATCH $d"; diff /tmp/c44_src_$$.md5 /tmp/c44_dst_$$.md5; ok=1; fi
done
exit $ok
