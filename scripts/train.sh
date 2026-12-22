#!/bin/sh
set -eu

usage() {
    echo "Usage: sh scripts/train.sh -g GPUS -d {3dmatch|kitti} [-c CONFIG] [-b BATCH_PER_GPU] [-n RUN_NAME]"
}

gpus=
dataset=
config=
batch=
name=
while getopts 'g:d:c:b:n:h' option; do
    case "$option" in
        g) gpus=$OPTARG ;;
        d) dataset=$OPTARG ;;
        c) config=${OPTARG%.py} ;;
        b)
            case "$OPTARG" in ''|0*|*[!0-9]*) usage >&2; exit 2 ;; esac
            batch=$OPTARG ;;
        n) name=$OPTARG ;;
        h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[ "$#" -eq 0 ] || { usage >&2; exit 2; }
case "$gpus" in ''|0*|*[!0-9]*) usage >&2; exit 2 ;; esac
case "$dataset" in
    3dmatch) config=${config:-r2_3dmatch_original} ;;
    kitti) config=${config:-r2_kitti} ;;
    *) usage >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
name=${name:-$config}
case "$name" in .|..|*/*) echo "Invalid run name: $name" >&2; exit 2 ;; esac
case "$config" in
    */*) echo "Use a config name from configs/." >&2; exit 2 ;;
    "r2_$dataset"|"r2_${dataset}_"*) ;;
    *) echo "Config $config does not match $dataset." >&2; exit 2 ;;
esac
file="configs/$config.py"
[ -f "$file" ] || { echo "Missing $file" >&2; exit 2; }

if [ -n "$batch" ]; then
    set -- --batch-size "$batch"
fi

exec torchrun --standalone --nproc-per-node="$gpus" train.py \
    --config "$file" \
    --data-root "${R2_DATA_ROOT:-data/$dataset}" \
    --output-dir "${R2_OUTPUT_DIR:-outputs}/$dataset/$name" "$@"
