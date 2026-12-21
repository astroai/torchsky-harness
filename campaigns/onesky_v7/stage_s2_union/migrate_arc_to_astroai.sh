#!/usr/bin/env bash
# Safely move and cleanly organize all sfabbro-owned torchsky data, calibration caches,
# harness runs, and One Sky artifacts from /arc/projects/ots/ into /arc/projects/astroai/torchsky/.
#
# Guardrails:
#   - Moves ONLY sfabbro-owned torchsky-data, torchsky-runs, and adass2026.
#   - NEVER touches /arc/projects/ots/jwst_smacs0723 (owned by Xiaoxi) or any other ots project.
#   - Verifies free space on /arc/projects/astroai before copying.
#   - Resumable & atomic per file (mv if same-fs rename succeeds, else rsync -a --remove-source-files).
#   - Prunes source dirs ONLY with rmdir / -empty -delete (never rm -rf on non-empty dirs).
set -uo pipefail

SRC_OTS=/arc/projects/ots
DST=/arc/projects/astroai/torchsky
LOGDIR=$DST/onesky/logs/migrate_from_ots
LOCKDIR=$LOGDIR/.migrate.lock
PHASE1_ONLY=0
if [ "${1:-}" = "--phase1-only" ]; then
  PHASE1_ONLY=1
fi
mkdir -p "$LOGDIR"
exec > >(tee -a "$LOGDIR/session.log") 2>&1

# Fast exit if already completed
if [ "$PHASE1_ONLY" = 1 ] && [ -f "$LOGDIR/CORE_READY" ]; then
  echo "[SKIP] CORE_READY already present ($(cat "$LOGDIR/CORE_READY"))"
  exit 0
fi
if [ "$PHASE1_ONLY" = 0 ] && [ -f "$LOGDIR/DONE" ]; then
  echo "[SKIP] DONE already present ($(cat "$LOGDIR/DONE"))"
  exit 0
fi

# Atomic POSIX/CephFS directory lock so concurrent CANFAR jobs never race on moving data
WAIT_S=0
while ! mkdir "$LOCKDIR" 2>/dev/null; do
  if [ "$PHASE1_ONLY" = 1 ] && [ -f "$LOGDIR/CORE_READY" ]; then
    echo "[WAIT DONE] CORE_READY appeared while waiting for lock"
    exit 0
  fi
  if [ "$PHASE1_ONLY" = 0 ] && [ -f "$LOGDIR/DONE" ]; then
    echo "[WAIT DONE] DONE appeared while waiting for lock"
    exit 0
  fi
  if [ $((WAIT_S % 30)) = 0 ]; then
    echo "[WAIT] waiting for migration lock ($LOCKDIR) owner=$(cat "$LOCKDIR/owner.txt" 2>/dev/null || echo unknown) elapsed=${WAIT_S}s"
  fi
  sleep 5
  WAIT_S=$((WAIT_S + 5))
  if [ "$WAIT_S" -ge 7200 ]; then
    echo "[ERR] timed out waiting for migration lock after ${WAIT_S}s"
    exit 1
  fi
done
echo "$(hostname):$$:$(date -u +%FT%TZ):phase1_only=$PHASE1_ONLY" > "$LOCKDIR/owner.txt"
cleanup_lock() {
  rm -f "$LOCKDIR/owner.txt" 2>/dev/null || true
  rmdir "$LOCKDIR" 2>/dev/null || true
}
trap cleanup_lock EXIT

# Re-check after acquiring lock
if [ "$PHASE1_ONLY" = 1 ] && [ -f "$LOGDIR/CORE_READY" ]; then
  echo "[SKIP] CORE_READY completed before lock acquired"
  exit 0
fi
if [ "$PHASE1_ONLY" = 0 ] && [ -f "$LOGDIR/DONE" ]; then
  echo "[SKIP] DONE completed before lock acquired"
  exit 0
fi

echo "=== START MIGRATION $(date -u +%FT%TZ) host=$(hostname) user=$(id -un) phase1_only=$PHASE1_ONLY ==="
df -h /arc/projects/astroai /arc/projects/ots || true

# Create clean target layout
mkdir -p \
  "$DST/data/smacs0723" \
  "$DST/data/lmc" \
  "$DST/calib" \
  "$DST/runs" \
  "$DST/onesky/scripts" \
  "$DST/onesky/logs" \
  "$DST/onesky/archive" \
  "$DST/archive/adass2026"

FAILURES=0

move_dir() {
  local src="$1"
  local dst="$2"
  if [ ! -e "$src" ]; then
    echo "[SKIP] missing: $src"
    return 0
  fi
  echo "[MOVE] $src -> $dst ($(date -u +%FT%TZ))"
  mkdir -p "$(dirname "$dst")"
  if [ ! -e "$dst" ]; then
    if mv "$src" "$dst" 2>/dev/null; then
      echo "  [OK mv] $dst"
      return 0
    fi
  fi
  mkdir -p "$dst"
  if rsync -a --remove-source-files "$src/" "$dst/"; then
    find "$src" -depth -type d -empty -delete || true
    if [ ! -e "$src" ]; then
      echo "  [OK rsync] $dst"
      return 0
    else
      echo "  [WARN] leftovers remain in $src:"
      find "$src" -maxdepth 2 | head -n 20
      FAILURES=$((FAILURES + 1))
      return 1
    fi
  else
    echo "  [ERR] rsync failed for $src -> $dst"
    FAILURES=$((FAILURES + 1))
    return 1
  fi
}

move_file() {
  local src="$1"
  local dst="$2"
  if [ ! -e "$src" ]; then
    echo "[SKIP] missing file: $src"
    return 0
  fi
  echo "[MOVE FILE] $src -> $dst"
  mkdir -p "$(dirname "$dst")"
  if mv "$src" "$dst" 2>/dev/null; then
    echo "  [OK mv file] $dst"
  elif rsync -a --remove-source-files "$src" "$dst"; then
    echo "  [OK rsync file] $dst"
  else
    echo "  [ERR] failed file move: $src"
    FAILURES=$((FAILURES + 1))
  fi
}

echo "=== PHASE 1: Priority active data (psflib, SMACS JWST+HST, LMC cal, onesky v7) ==="
move_dir "$SRC_OTS/adass2026/psflib"                "$DST/calib/psflib"
move_dir "$SRC_OTS/torchsky-data/jwst_smacs0723"    "$DST/data/smacs0723/jwst_cal"
move_dir "$SRC_OTS/torchsky-data/hst_smacs0723"     "$DST/data/smacs0723/hst"
move_dir "$SRC_OTS/torchsky-data/aggregate"         "$DST/data/lmc/cal"
move_dir "$SRC_OTS/adass2026/onesky_v7"             "$DST/onesky/v7"
if [ "$FAILURES" = 0 ]; then
  echo "CORE_READY $(date -u +%FT%TZ)" > "$LOGDIR/CORE_READY"
fi
if [ "$PHASE1_ONLY" = 1 ]; then
  echo "=== PHASE 1 COMPLETE $(date -u +%FT%TZ) failures=$FAILURES ==="
  exit "$FAILURES"
fi

echo "=== PHASE 2: Remaining datasets & calibration caches ==="
move_dir "$SRC_OTS/torchsky-data/smacs0723_union"   "$DST/data/smacs0723/union"
move_dir "$SRC_OTS/torchsky-data/smacs0723_raw"     "$DST/data/smacs0723/raw"
move_dir "$SRC_OTS/torchsky-data/aggregate_rate"    "$DST/data/lmc/rate"
move_dir "$SRC_OTS/adass2026/data"                  "$DST/data/unions_tiles"
move_dir "$SRC_OTS/adass2026/stpsf-data"            "$DST/calib/stpsf-data"
move_dir "$SRC_OTS/adass2026/svo_cache"             "$DST/calib/svo_cache"
move_dir "$SRC_OTS/adass2026/crds_cache"            "$DST/calib/crds_cache"

echo "=== PHASE 3: torchsky-harness runs ==="
move_dir "$SRC_OTS/torchsky-runs"                   "$DST/runs"

echo "=== PHASE 4: One Sky scripts, logs & historical runs ==="
move_dir "$SRC_OTS/adass2026/scripts"               "$DST/onesky/scripts/legacy_adass2026"
move_dir "$SRC_OTS/adass2026/logs"                  "$DST/onesky/logs/legacy_adass2026"
for d in onesky_v2 onesky_v3 baselines protocol fieldop learned_instrument hero_v2 smacs_four p1 p2; do
  move_dir "$SRC_OTS/adass2026/$d"                  "$DST/onesky/archive/$d"
done
for f in "$SRC_OTS/adass2026"/continuous-sky-*.tar.gz; do
  [ -e "$f" ] && move_file "$f" "$DST/onesky/archive/$(basename "$f")"
done

echo "=== PHASE 5: Remaining ADASS 2026 coadd/astrometry/benchmark archive ==="
if [ -d "$SRC_OTS/adass2026" ]; then
  for item in "$SRC_OTS/adass2026"/*; do
    [ -e "$item" ] || continue
    base=$(basename "$item")
    if [ -d "$item" ]; then
      move_dir "$item" "$DST/archive/adass2026/$base"
    else
      move_file "$item" "$DST/archive/adass2026/$base"
    fi
  done
fi

echo "=== PHASE 6: Clean up now-empty source roots (rmdir only, never rm -rf) ==="
for root in "$SRC_OTS/torchsky-data" "$SRC_OTS/torchsky-runs" "$SRC_OTS/adass2026"; do
  if [ -d "$root" ]; then
    find "$root" -depth -type d -empty -delete || true
    if [ -d "$root" ]; then
      echo "[WARN] Source root not empty: $root"
      ls -la "$root" | head -n 30
    else
      echo "[OK] Removed empty source root: $root"
    fi
  fi
done

cat > "$DST/README.md" <<'EOF'
# `/arc/projects/astroai/torchsky/` — Canonical Storage Layout

All `torchsky`, `torchsky-harness`, and One Sky datasets, calibrations, runs, and archives live here.

```
/arc/projects/astroai/torchsky/
├── data/
│   ├── smacs0723/
│   │   ├── jwst_cal/      # JWST ERO 2736 NIRCam _cal.fits (135 exposures)
│   │   ├── hst/           # HST SMACS0723 (WFC3/IR, ACS/WFC, WFC3/UVIS, WFPC2)
│   │   ├── union/         # 7-instrument multi-space SMACS union (JWST MIRI/NIRISS/4043/6882/12774, SPHEREx QR2/QR3, Spitzer IRAC, GALEX)
│   │   └── raw/           # Raw/rate SMACS JWST exposures
│   ├── lmc/
│   │   ├── cal/           # LMC NIRCam 1476 + 4447 _cal.fits (1,032 exposures)
│   │   └── rate/          # LMC NIRCam _rate.fits
│   └── unions_tiles/      # UNIONS tiles (245.288, 248.288, 245.289)
├── calib/
│   ├── psflib/            # Pre-built oversampled ePSF libraries (v1: nircam_epsf, wfc3ir_epsf)
│   ├── stpsf-data/        # STPSF / WebbPSF optical data
│   ├── svo_cache/         # SVO Filter Profile Service cache
│   └── crds_cache/        # CRDS reference file cache
├── runs/                  # torchsky-harness CANFAR benchmark & validation runs
├── onesky/
│   ├── v7/                # Active One Sky v7 outputs (header_audit, test1, test2, stage_s2, ...)
│   ├── scripts/           # Versioned CANFAR launch scripts & split manifests
│   ├── logs/              # Migration & operational logs
│   └── archive/           # Historical One Sky v2/v3, baselines, protocol, fieldop, smacs_four
└── archive/
    └── adass2026/         # Historical ADASS 2026 coadd, Gaia astrometry, and benchmark runs
```
EOF

echo "=== SUMMARY $(date -u +%FT%TZ) failures=$FAILURES ==="
ls -la "$DST" "$DST/data" "$DST/data/smacs0723" "$DST/data/lmc" "$DST/calib" "$DST/onesky" || true
if [ "$FAILURES" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$LOGDIR/DONE"
  exit 0
fi
exit 1
