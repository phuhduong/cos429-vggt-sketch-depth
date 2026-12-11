#!/bin/bash
# Login-node driver (needs internet): download batch -> render on a CPU node -> delete meshes -> next.
# One batch on disk at a time (prefetching filled the quota and killed a training job on 2026-12-10).
# Resumable: finished batches are marked done; renders and conversions skip existing outputs.
set -uo pipefail
ABO=/scratch/network/$USER/abo; cd /scratch/network/$USER/vggt-benchmark
mkdir -p $ABO/glb $ABO/renders $ABO/done
download() {  # $1 = batch file of 'path' lines
  # never crowd out training jobs: download only while scratch usage is <= 80 GiB (soft quota 93)
  while [ "$(checkquota | awk '/scratch network   \/scratch/ {gsub("GiB","",$4); print int($5); exit}')" -gt 80 ]; do echo "$(date -Is) waiting for quota"; sleep 300; done
  local b=$(basename $1 .txt); mkdir -p $ABO/glb/$b
  # skip meshes already on disk or already converted+indexed
  xargs -P 8 -I{} sh -c 'f='$ABO'/glb/'$b'/$(basename {}); id=$(basename {} .glb); [ -s $f ] || [ -f data/index/abo_$id.json ] || curl -sSfL --retry 3 -o $f.part https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/{} && mv $f.part $f' < $1
}
batches=($(ls $ABO/batches/*.txt | sort))
for i in "${!batches[@]}"; do
  b=$(basename ${batches[$i]} .txt)
  [ -f $ABO/done/$b ] && continue
  download ${batches[$i]}   # no-op for meshes present or converted
  echo "$(date -Is) batch $b downloaded: $(ls $ABO/glb/$b/*.glb | wc -l) meshes, $(du -sh $ABO/glb/$b | cut -f1)"
  jid=$(sbatch --parsable scripts/abo/render.sbatch $b)
  while squeue -h -j $jid | grep -q .; do sleep 30; done
  state=$(sacct -j $jid -X -n -P --format=State | head -1)
  echo "$(date -Is) batch $b render job $jid $state"
  if [ "$state" = COMPLETED ]; then
    # delete meshes only once each is converted+indexed or has a recorded render failure
    for g in $ABO/glb/$b/*.glb; do id=$(basename $g .glb); { [ -f data/index/abo_$id.json ] || [ -f $ABO/renders/$id.failed ]; } && rm -f $g; done
    left=$(ls $ABO/glb/$b/*.glb 2>/dev/null | wc -l); echo "$(date -Is) batch $b meshes left after cleanup: $left"
    [ $left -eq 0 ] && { rm -rf $ABO/glb/$b $ABO/glb/$b.*; touch $ABO/done/$b; }
  fi
done
echo "$(date -Is) ALL BATCHES PROCESSED: $(ls $ABO/done | wc -l)/${#batches[@]}"
