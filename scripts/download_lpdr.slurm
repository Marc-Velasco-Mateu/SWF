#!/bin/bash
#SBATCH --job-name=lpdr_download
#SBATCH --array=0-2%3
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# Download LPDR v3.1 GeoTIFFs (2017-2019) with a "tarball + sync" strategy:
#   1. Tarball : download <year>.tar.gz, test it, extract it and move the .tif files
#                flat into $DEST/<year>/ (original mtimes are kept).
#   2. Sync    : wget -N against the live <year>/ folder, which may be newer than the
#                2021 tarballs; only files that differ from the tarball are fetched.
#   3. Checks  : count data/QA files, report missing DOY/overpass combinations, du -sh.
#   4. Cleanup : remove tarball and extract folder only if every step succeeded.
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs && sbatch scripts/download_lpdr.slurm
#
# See notebooks/01_Data_download.ipynb for the rationale and dataset description.

set -euo pipefail
umask 002

YEARS=(2017 2018 2019)
YEAR="${YEARS[${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; submit with sbatch}]}"

BASE_URL="http://files.ntsg.umt.edu/data/LPDR_v3/GeoTif"
DEST="/media/disk/databases/LPDR_v3"
TMP="$DEST/_tmp"
TARBALL="$TMP/${YEAR}.tar.gz"
EXTRACT="$TMP/${YEAR}_extract"
OUT="$DEST/${YEAR}"
SYNC_LOG="$TMP/sync_${YEAR}.log"
LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
MIN_TIFS=700          # skip the tarball step if the year folder already has this many .tif

HOST="$(hostname)"
OK=1                  # set to 0 by any failed step; cleanup only runs if still 1

log()        { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [$YEAR] $*"; }
step_start() { STEP_T0=$(date +%s); log "===== START: $* ====="; }
step_end()   { log "===== END: $* ($(( $(date +%s) - STEP_T0 )) s) ====="; }
fail()       { OK=0; log "ERROR: $*"; }
count_tifs() { find "$OUT" -maxdepth 1 -type f -name "$1" | wc -l; }

mkdir -p "$TMP" "$OUT" "$LOG_DIR"

log "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID} on host $HOST, year $YEAR"
log "BASE_URL=$BASE_URL"
log "DEST=$DEST"

# ---------------------------------------------------------------------------
# Step 1: tarball
# ---------------------------------------------------------------------------
step_start "tarball"
N_EXISTING=$(count_tifs "*.tif")
if (( N_EXISTING >= MIN_TIFS )); then
    log "$OUT already holds $N_EXISTING .tif files (>= $MIN_TIFS): skipping tarball step"
else
    log "$OUT holds $N_EXISTING .tif files: downloading tarball"
    if ! wget -c --no-verbose -P "$TMP" "$BASE_URL/${YEAR}.tar.gz"; then
        fail "tarball download failed"
    elif ! gzip -t "$TARBALL"; then
        fail "tarball integrity check (gzip -t) failed"
    else
        log "Tarball OK: $(du -h "$TARBALL" | cut -f1)"
        log "First entries of the archive (internal layout):"
        # '|| true': head closes the pipe early and tar gets SIGPIPE, which pipefail would turn into an error
        { tar -tzf "$TARBALL" | head -n 20 || true; } | sed 's/^/    /'

        mkdir -p "$EXTRACT"
        # No -m flag: original mtimes are kept, so the later 'wget -N' skips unchanged files
        if ! tar -xzf "$TARBALL" --no-same-owner -C "$EXTRACT"; then
            fail "tarball extraction failed"
        else
            N_BEFORE=$(count_tifs "*.tif")
            # Flatten: move the year's .tif files from wherever they are in the archive.
            # -n: never overwrite a file that is already in $OUT (it may be a newer synced copy).
            find "$EXTRACT" -type f -name "AMSRU_Mland_${YEAR}*.tif" -exec mv -n -t "$OUT" {} +
            N_AFTER=$(count_tifs "*.tif")
            log "Moved $(( N_AFTER - N_BEFORE )) .tif files into $OUT (now $N_AFTER)"
        fi
    fi
fi
step_end "tarball"

# ---------------------------------------------------------------------------
# Step 2: sync against the live folder
# ---------------------------------------------------------------------------
# With -nH the remote path is data/LPDR_v3/GeoTif/<year>/<file>.tif; --cut-dirs=4 drops
# those 4 directories so the files land directly in $OUT.
step_start "sync"
set +e
wget -r -l 1 -nH --cut-dirs=4 -np -N -w 0.5 --no-verbose -A "*.tif" \
     -P "$OUT" "$BASE_URL/${YEAR}/" 2>&1 | tee "$SYNC_LOG"
SYNC_RC=${PIPESTATUS[0]}
set -e
if (( SYNC_RC != 0 )); then
    fail "sync wget exited with code $SYNC_RC (see $SYNC_LOG)"
fi

# Leftovers wget may write next to the data
rm -f "$OUT/robots.txt" "$OUT"/index.html*

# Files actually downloaded: '->' lines for .tif files ('index.html' lines also contain '->')
mapfile -t SYNCED < <(grep -- '->' "$SYNC_LOG" | grep '\.tif"' \
                      | sed 's/.*-> "\([^"]*\)".*/\1/' | xargs -r -n1 basename || true)
log "Sync downloaded ${#SYNCED[@]} file(s) that differ from the tarball:"
for f in "${SYNCED[@]}"; do echo "    $f"; done

cp "$SYNC_LOG" "$LOG_DIR/sync_${YEAR}_${SLURM_ARRAY_JOB_ID:-manual}.log"
log "Sync log copied to $LOG_DIR/sync_${YEAR}_${SLURM_ARRAY_JOB_ID:-manual}.log"
step_end "sync"

# ---------------------------------------------------------------------------
# Step 3: checks
# ---------------------------------------------------------------------------
step_start "checks"
N_DATA=$(count_tifs "AMSRU_Mland_${YEAR}???[AD].tif")
N_QA=$(count_tifs "*_QA.tif")
if (( (YEAR % 4 == 0 && YEAR % 100 != 0) || YEAR % 400 == 0 )); then NDAYS=366; else NDAYS=365; fi
log "Data files: $N_DATA / $(( NDAYS * 2 ))   QA files: $N_QA / $(( NDAYS * 2 ))"

MISSING_DATA=()
MISSING_QA=()
for (( d = 1; d <= NDAYS; d++ )); do
    DOY=$(printf '%03d' "$d")
    for P in A D; do
        STEM="AMSRU_Mland_${YEAR}${DOY}${P}"
        [[ -f "$OUT/${STEM}.tif"    ]] || MISSING_DATA+=("${DOY}${P}")
        [[ -f "$OUT/${STEM}_QA.tif" ]] || MISSING_QA+=("${DOY}${P}")
    done
done
log "Missing data DOY/overpass combinations: ${#MISSING_DATA[@]}"
(( ${#MISSING_DATA[@]} )) && echo "${MISSING_DATA[*]}" | fold -s -w 100 | sed 's/^/    /'
log "Missing QA DOY/overpass combinations: ${#MISSING_QA[@]}"
(( ${#MISSING_QA[@]} )) && echo "${MISSING_QA[*]}" | fold -s -w 100 | sed 's/^/    /'
log "Disk usage: $(du -sh "$OUT" | cut -f1)  $OUT"
step_end "checks"

# ---------------------------------------------------------------------------
# Step 4: cleanup
# ---------------------------------------------------------------------------
step_start "cleanup"
if (( OK == 1 )); then
    rm -f "$TARBALL" "$SYNC_LOG"
    rm -rf "$EXTRACT"
    log "Removed tarball, extract folder and temporary sync log"
    # rmdir only succeeds if _tmp is empty, i.e. no other array task is still using it
    if rmdir "$TMP" 2>/dev/null; then
        log "Removed $TMP"
    else
        log "$TMP still in use by another task (left in place)"
    fi
    step_end "cleanup"
    log "Done: all steps succeeded"
else
    log "Some step failed: keeping $TARBALL, $EXTRACT and $SYNC_LOG for inspection / resume"
    step_end "cleanup"
    exit 1
fi
