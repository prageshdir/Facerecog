#!/usr/bin/env bash
# =============================================================================
# backup_db.sh — Database backup script for Face and Gait Recognition System
# =============================================================================
# Creates a timestamped pg_dump of the facerecog_db, optionally compresses it,
# and rotates old backups beyond the retention window.
# =============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

log()  { echo -e "${CYAN}[$(date '+%Y-%m-%d %H:%M:%S')] $*${RESET}"; }
ok()   { echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')] OK  $*${RESET}"; }
warn() { echo -e "${YELLOW}[$(date '+%Y-%m-%d %H:%M:%S')] WRN $*${RESET}"; }
fail() { echo -e "${RED}[$(date '+%Y-%m-%d %H:%M:%S')] ERR $*${RESET}"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${PROJECT_ROOT}/deployment/docker-compose.yml"
ENV_FILE="${PROJECT_ROOT}/.env"

# ---------------------------------------------------------------------------
# Configuration (override via environment or .env)
# ---------------------------------------------------------------------------
BACKUP_DIR="${BACKUP_DIR:-${PROJECT_ROOT}/backups}"
BACKUP_RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-30}"
COMPRESS="${COMPRESS:-true}"
POSTGRES_CONTAINER="${POSTGRES_CONTAINER:-facerecog_postgres}"

# Load .env if present
if [[ -f "${ENV_FILE}" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "${ENV_FILE}"
    set +a
fi

POSTGRES_USER="${POSTGRES_USER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-facerecog_db}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-changeme_in_production}"

# Determine compose command
if docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD="docker compose"
else
    COMPOSE_CMD="docker-compose"
fi

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
BACKUP_TYPE="full"
RESTORE_FILE=""

for arg in "$@"; do
    case $arg in
        --restore=*)   RESTORE_FILE="${arg#*=}" ;;
        --schema-only) BACKUP_TYPE="schema" ;;
        --data-only)   BACKUP_TYPE="data" ;;
        --no-compress) COMPRESS="false" ;;
        --list)
            log "Available backups:"
            ls -lh "${BACKUP_DIR}"/*.sql* 2>/dev/null || echo "  No backups found in ${BACKUP_DIR}"
            exit 0
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --restore=FILE   Restore from a backup file"
            echo "  --schema-only    Back up schema only (no data)"
            echo "  --data-only      Back up data only (no schema)"
            echo "  --no-compress    Do not gzip the output"
            echo "  --list           List available backups"
            echo ""
            echo "Environment variables:"
            echo "  BACKUP_DIR              Directory to store backups (default: ./backups)"
            echo "  BACKUP_RETENTION_DAYS   Days to keep backups (default: 30)"
            echo "  COMPRESS                Compress output with gzip (default: true)"
            exit 0
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Restore mode
# ---------------------------------------------------------------------------
if [[ -n "${RESTORE_FILE}" ]]; then
    [[ -f "${RESTORE_FILE}" ]] || fail "Restore file not found: ${RESTORE_FILE}"

    warn "This will overwrite the database '${POSTGRES_DB}'. All current data will be lost."
    read -rp "Type 'yes' to confirm restore: " confirm
    [[ "${confirm}" == "yes" ]] || { log "Restore aborted."; exit 0; }

    log "Restoring database from: ${RESTORE_FILE}"

    # Decompress if needed
    RESTORE_CMD="cat"
    [[ "${RESTORE_FILE}" == *.gz ]] && RESTORE_CMD="gunzip -c"

    # Drop and recreate the database
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
        psql -U "${POSTGRES_USER}" -c "DROP DATABASE IF EXISTS ${POSTGRES_DB};" postgres
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
        psql -U "${POSTGRES_USER}" -c "CREATE DATABASE ${POSTGRES_DB};" postgres

    # Restore
    ${RESTORE_CMD} "${RESTORE_FILE}" | \
        ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
            psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}"

    ok "Database restored from ${RESTORE_FILE}"
    exit 0
fi

# ---------------------------------------------------------------------------
# Backup mode
# ---------------------------------------------------------------------------
log "Starting database backup (type: ${BACKUP_TYPE})..."

# Create backup directory
mkdir -p "${BACKUP_DIR}"

# Timestamp
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
HOSTNAME_SHORT=$(hostname -s 2>/dev/null || echo "localhost")
BACKUP_BASENAME="facerecog_${POSTGRES_DB}_${BACKUP_TYPE}_${TIMESTAMP}_${HOSTNAME_SHORT}"
BACKUP_FILE="${BACKUP_DIR}/${BACKUP_BASENAME}.sql"

# ---------------------------------------------------------------------------
# Check that postgres container is running
# ---------------------------------------------------------------------------
if ! docker ps --filter "name=${POSTGRES_CONTAINER}" --filter "status=running" -q | grep -q .; then
    # Fallback: try direct psql if available
    if command -v pg_dump >/dev/null 2>&1; then
        warn "Docker container '${POSTGRES_CONTAINER}' not found — using local pg_dump"
        USE_DOCKER=false
    else
        fail "PostgreSQL container '${POSTGRES_CONTAINER}' is not running and pg_dump not found locally."
    fi
else
    USE_DOCKER=true
fi

# ---------------------------------------------------------------------------
# Build pg_dump flags
# ---------------------------------------------------------------------------
DUMP_FLAGS="--no-password --verbose --format=plain"
case ${BACKUP_TYPE} in
    schema) DUMP_FLAGS="${DUMP_FLAGS} --schema-only" ;;
    data)   DUMP_FLAGS="${DUMP_FLAGS} --data-only" ;;
    full)   DUMP_FLAGS="${DUMP_FLAGS}" ;;
esac

# ---------------------------------------------------------------------------
# Run pg_dump
# ---------------------------------------------------------------------------
log "Running pg_dump..."
START_TIME=$(date +%s)

if [[ "${USE_DOCKER}" == "true" ]]; then
    docker exec -e PGPASSWORD="${POSTGRES_PASSWORD}" "${POSTGRES_CONTAINER}" \
        pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" ${DUMP_FLAGS} \
        > "${BACKUP_FILE}"
else
    PGPASSWORD="${POSTGRES_PASSWORD}" pg_dump \
        -h localhost -p "${POSTGRES_PORT:-5432}" \
        -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" ${DUMP_FLAGS} \
        > "${BACKUP_FILE}"
fi

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

ok "pg_dump completed in ${DURATION}s"

# ---------------------------------------------------------------------------
# Compress
# ---------------------------------------------------------------------------
if [[ "${COMPRESS}" == "true" ]]; then
    log "Compressing backup with gzip..."
    gzip -9 "${BACKUP_FILE}"
    BACKUP_FILE="${BACKUP_FILE}.gz"
    ok "Compressed: ${BACKUP_FILE}"
fi

# ---------------------------------------------------------------------------
# Compute checksum
# ---------------------------------------------------------------------------
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${BACKUP_FILE}" > "${BACKUP_FILE}.sha256"
    ok "SHA-256 checksum written: ${BACKUP_FILE}.sha256"
fi

# ---------------------------------------------------------------------------
# Report file size
# ---------------------------------------------------------------------------
FILE_SIZE=$(du -sh "${BACKUP_FILE}" | cut -f1)
ok "Backup file: ${BACKUP_FILE} (${FILE_SIZE})"

# ---------------------------------------------------------------------------
# Rotate old backups
# ---------------------------------------------------------------------------
log "Rotating backups older than ${BACKUP_RETENTION_DAYS} days..."
DELETED=0
while IFS= read -r -d '' old_file; do
    rm -f "${old_file}" "${old_file}.sha256" 2>/dev/null
    DELETED=$((DELETED + 1))
    warn "Deleted old backup: ${old_file}"
done < <(find "${BACKUP_DIR}" -name "facerecog_*.sql*" -mtime "+${BACKUP_RETENTION_DAYS}" -print0 2>/dev/null)

if [[ ${DELETED} -gt 0 ]]; then
    ok "Rotated ${DELETED} old backup(s)."
else
    log "No backups to rotate."
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
BACKUP_COUNT=$(find "${BACKUP_DIR}" -name "facerecog_*.sql*" ! -name "*.sha256" | wc -l)

echo ""
echo -e "${BOLD}${GREEN}Backup completed successfully!${RESET}"
echo ""
echo -e "  File:          ${CYAN}${BACKUP_FILE}${RESET}"
echo -e "  Size:          ${CYAN}${FILE_SIZE}${RESET}"
echo -e "  Duration:      ${CYAN}${DURATION}s${RESET}"
echo -e "  Total backups: ${CYAN}${BACKUP_COUNT}${RESET} (retention: ${BACKUP_RETENTION_DAYS} days)"
echo ""
echo -e "  To restore:  ${CYAN}$0 --restore=${BACKUP_FILE}${RESET}"
echo ""
