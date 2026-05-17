#!/usr/bin/env bash
# =============================================================================
# stop.sh — Stop the Face and Gait Recognition System
# =============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

log()  { echo -e "${CYAN}[$(date '+%H:%M:%S')] $*${RESET}"; }
ok()   { echo -e "${GREEN}[$(date '+%H:%M:%S')] OK  $*${RESET}"; }
warn() { echo -e "${YELLOW}[$(date '+%H:%M:%S')] WRN $*${RESET}"; }
fail() { echo -e "${RED}[$(date '+%H:%M:%S')] ERR $*${RESET}"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${PROJECT_ROOT}/deployment/docker-compose.yml"
ENV_FILE="${PROJECT_ROOT}/.env"

# Determine compose command
if docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD="docker compose"
else
    COMPOSE_CMD="docker-compose"
fi

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
REMOVE_VOLUMES=false
REMOVE_IMAGES=false

for arg in "$@"; do
    case $arg in
        --volumes|-v) REMOVE_VOLUMES=true ;;
        --images|-i)  REMOVE_IMAGES=true ;;
        --all|-a)     REMOVE_VOLUMES=true; REMOVE_IMAGES=true ;;
        --help|-h)
            echo "Usage: $0 [--volumes] [--images] [--all]"
            echo "  --volumes  Also remove Docker volumes (WARNING: deletes database data)"
            echo "  --images   Also remove built Docker images"
            echo "  --all      Remove containers, volumes and images"
            exit 0
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Confirm destructive operations
# ---------------------------------------------------------------------------
if [[ "${REMOVE_VOLUMES}" == "true" ]]; then
    warn "WARNING: --volumes flag will DELETE all database data and uploaded files!"
    read -rp "Are you sure? Type 'yes' to confirm: " confirm
    [[ "${confirm}" == "yes" ]] || { log "Aborted."; exit 0; }
fi

# ---------------------------------------------------------------------------
# Stop services
# ---------------------------------------------------------------------------
log "Stopping all services..."

DOWN_ARGS=""
[[ "${REMOVE_VOLUMES}" == "true" ]] && DOWN_ARGS="${DOWN_ARGS} -v"
[[ "${REMOVE_IMAGES}"  == "true" ]] && DOWN_ARGS="${DOWN_ARGS} --rmi local"

# Gracefully stop application services first (allow in-flight requests to finish)
log "Gracefully stopping application services..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE:-/dev/null}" \
    stop --timeout 30 backend celery_worker celery_beat frontend nginx 2>/dev/null || true

# Then stop infrastructure
log "Stopping infrastructure services..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE:-/dev/null}" \
    down ${DOWN_ARGS} --remove-orphans

ok "All containers stopped."

if [[ "${REMOVE_VOLUMES}" == "true" ]]; then
    warn "Volumes removed — database data has been deleted."
fi

if [[ "${REMOVE_IMAGES}" == "true" ]]; then
    ok "Local images removed."
fi

# ---------------------------------------------------------------------------
# Final status
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}${GREEN}System stopped.${RESET}"
echo ""
echo -e "  To start again:   ${CYAN}${SCRIPT_DIR}/start.sh${RESET}"
echo -e "  To backup data:   ${CYAN}${SCRIPT_DIR}/backup_db.sh${RESET}"
echo ""
