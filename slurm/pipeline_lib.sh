#!/bin/bash
# Shared by slurm/submit_pipeline.sh and slurm/submit_export.sh (sourced, not run).
# Parses "<version>[:<qa>[:<bits>]]" specs, --test and --reference, sets the cube / tabular paths, checks them
# before anything is submitted, and submits one export job per pair.

SHARED_ROOT=/media/disk/databases/SWF_harmonised
TEST_ROOT=/data/users/mvelasco/watermint/harmonised/_test
QA_CHOICES="none lpdr_qc_ok"

die() { echo "ERROR: $*" >&2; exit 1; }

# parse_args "$@": fills VERSIONS, QAS, BITS, TEST, REFERENCE. A spec is <version>[:<qa>[:<bits>]]:
#   qa    none (default) | lpdr_qc_ok (redundant with the vsm/fwns filters, kept for completeness)
#   bits  comma-separated LPDR QA bits (0-7) whose rows are dropped (--qa-exclude-bits), e.g. 5,6,7
# DEFAULT_SPECS (set by the caller, may be empty) is used when no spec is given.
parse_args() {
    VERSIONS=(); QAS=(); BITS=(); TEST=0; REFERENCE=""
    while (( $# )); do
        case "$1" in
            --test) TEST=1 ;;
            --reference) [[ $# -ge 2 ]] || usage; REFERENCE="$2"; shift ;;
            -h|--help) usage ;;
            -*) echo "unknown option $1" >&2; usage ;;
            *) add_spec "$1" ;;
        esac
        shift
    done
    if (( ! ${#VERSIONS[@]} )); then
        (( ${#DEFAULT_SPECS[@]} )) || { echo "no <version>[:<qa>[:<bits>]] given" >&2; usage; }
        for s in "${DEFAULT_SPECS[@]}"; do add_spec "$s"; done
    fi
    if [[ -n "$REFERENCE" && ! -e "$REFERENCE" ]]; then die "--reference $REFERENCE does not exist"; fi

    if (( TEST )); then
        CUBE="$TEST_ROOT/swf_harmonised_201701_025deg.zarr"
        OUT_ROOT="$TEST_ROOT/tabular"
        BUILD_ARGS=(--start-date 2017-01-01 --end-date 2017-01-31 --output "$CUBE" --overwrite)
        EXPORT_COMMON=(--cube "$CUBE" --out-root "$OUT_ROOT" --overwrite)   # tests replace earlier tests
    else
        CUBE="$SHARED_ROOT/swf_harmonised_2017-2018_025deg.zarr"
        OUT_ROOT="$SHARED_ROOT/tabular"
        BUILD_ARGS=(--output "$CUBE")
        EXPORT_COMMON=(--cube "$CUBE" --out-root "$OUT_ROOT")
    fi
    if [[ -n "$REFERENCE" ]]; then EXPORT_COMMON+=(--reference "$REFERENCE"); fi
}

# add_spec <version>[:<qa>[:<bits>]]
add_spec() {
    local v q b rest
    IFS=: read -r v q b rest <<< "$1"
    q="${q:-none}"
    [[ -z "$rest" ]] || die "'$1': too many ':' fields (expected <version>[:<qa>[:<bits>]])"
    [[ "$v" =~ ^[A-Za-z0-9._-]+$ ]] || die "version '$v': use only letters, digits, '.', '_' and '-'"
    [[ " $QA_CHOICES " == *" $q "* ]] || die "qa '$q' of '$1': must be one of: $QA_CHOICES"
    [[ -z "$b" || "$b" =~ ^[0-7](,[0-7])*$ ]] || die "bits '$b' of '$1': comma-separated QA bits 0-7, e.g. 5,6,7"
    for u in ${VERSIONS[@]+"${VERSIONS[@]}"}; do [[ "$u" != "$v" ]] || die "version '$v' given twice"; done
    VERSIONS+=("$v"); QAS+=("$q"); BITS+=("$b")
}

# require_writable <path> <what>: the path, or its first existing parent, must be a writable folder
require_writable() {
    local p="$1" what="$2"
    while [[ ! -e "$p" ]]; do p="$(dirname "$p")"; done
    [[ -d "$p" ]] || die "$what: $p is not a folder"
    [[ -w "$p" ]] || die "$what: folder $p is not writable by $(id -un) (groups: $(id -Gn)); fix the permissions or choose another location"
}

# check_exports: the tabular folder is writable and (outside --test) no version exists yet
check_exports() {
    require_writable "$OUT_ROOT" "tabular output ($OUT_ROOT)"
    if (( ! TEST )); then
        for v in "${VERSIONS[@]}"; do
            [[ ! -e "$OUT_ROOT/$v" ]] || die "version $OUT_ROOT/$v already exists; choose another name"
        done
    fi
}

# submit_exports [sbatch options...]: one export job per pair; prints the job ids
submit_exports() {
    local i jid extra
    for i in "${!VERSIONS[@]}"; do
        extra=()
        if [[ -n "${BITS[$i]}" ]]; then extra=(--qa-exclude-bits "${BITS[$i]}"); fi
        jid=$(sbatch --parsable "$@" slurm/export_tabular.slurm "${VERSIONS[$i]}" "${QAS[$i]}" "${EXPORT_COMMON[@]}" \
              ${extra[@]+"${extra[@]}"})
        jid=${jid%%;*}    # --parsable prints "jobid[;cluster]"
        echo "export_tabular ${VERSIONS[$i]} (qa=${QAS[$i]}, exclude bits: ${BITS[$i]:-none}): job $jid -> $OUT_ROOT/${VERSIONS[$i]}  log logs/export_tabular_${jid}.out"
    done
}
