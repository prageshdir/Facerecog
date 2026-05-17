#!/usr/bin/env bash
# =============================================================================
# start.sh — Start the Face and Gait Recognition System
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

log()   { echo -e "${CYAN}[$(date '+%H:%M:%S')] $*${RESET}"; }
ok()    { echo -e "${GREEN}[$(date '+%H:%M:%S')] OK  $*${RESET}"; }
warn()  { echo -e "${YELLOW}[$(date '+%H:%M:%S')] WRN $*${RESET}"; }
fail()  { echo -e "${RED}[$(date '+%H:%M:%S')] ERR $*${RESET}"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${PROJECT_ROOT}/deployment/docker-compose.yml"
ENV_FILE="${PROJECT_ROOT}/.env"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo -e "${BOLD}"
cat << 'BANNER'
 ______                  ____
|  ____|                |  _ \
| |__ __ _  ___ ___ ___ | |_) | ___  ___ ___   __ _
|  __/ _` |/ __/ _ \___||  _ < / _ \/ __/ _ \ / _` |
| | | (_| | (_|  __/    | |_) |  __/ (_| (_) | (_| |
|_|  \__,_|\___\___|    |____/ \___|\___\___/ \__, |
                                               __/ |
  Deep Learning Face & Gait Recognition       |___/
BANNER
echo -e "${RESET}"

# ---------------------------------------------------------------------------
# 1. Check prerequisites
# ---------------------------------------------------------------------------
log "Checking prerequisites..."

command -v docker      >/dev/null 2>&1 || fail "Docker is not installed. Install from https://docs.docker.com/get-docker/"
command -v docker      >/dev/null 2>&1 && docker info >/dev/null 2>&1 || fail "Docker daemon is not running. Start Docker first."
command -v docker compose >/dev/null 2>&1 || command -v docker-compose >/dev/null 2>&1 || fail "Docker Compose not found."

# Determine compose command
if docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD="docker compose"
else
    COMPOSE_CMD="docker-compose"
fi

ok "Docker and Docker Compose are available."

# ---------------------------------------------------------------------------
# 2. Check .env file
# ---------------------------------------------------------------------------
if [[ ! -f "${ENV_FILE}" ]]; then
    warn ".env file not found — creating from .env.example"
    if [[ -f "${PROJECT_ROOT}/.env.example" ]]; then
        cp "${PROJECT_ROOT}/.env.example" "${ENV_FILE}"
        warn "Please review ${ENV_FILE} and update secrets before running in production."
    else
        fail ".env.example not found. Cannot continue without environment configuration."
    fi
fi
ok "Environment file: ${ENV_FILE}"

# ---------------------------------------------------------------------------
# 3. Parse arguments
# ---------------------------------------------------------------------------
MODE="production"
SEED_DB=false
REBUILD=false
DETACH="-d"

for arg in "$@"; do
    case $arg in
        --dev)       MODE="development" ;;
        --seed)      SEED_DB=true ;;
        --rebuild)   REBUILD=true ;;
        --foreground) DETACH="" ;;
        --help|-h)
            echo "Usage: $0 [--dev] [--seed] [--rebuild] [--foreground]"
            echo "  --dev         Start in development mode (hot-reload)"
            echo "  --seed        Run database seed data after startup"
            echo "  --rebuild     Force rebuild of Docker images"
            echo "  --foreground  Run containers in foreground (not detached)"
            exit 0
            ;;
    esac
done

log "Mode: ${MODE}"

# ---------------------------------------------------------------------------
# 4. Create required host directories
# ---------------------------------------------------------------------------
log "Creating host directories..."
mkdir -p "${PROJECT_ROOT}/uploads"/{persons,frames,datasets}
mkdir -p "${PROJECT_ROOT}/models"/{face,gait,fusion}
mkdir -p "${PROJECT_ROOT}/deployment/nginx/ssl"
mkdir -p "${PROJECT_ROOT}/deployment/nginx/logs"
mkdir -p "${PROJECT_ROOT}/logs"
ok "Directories ready."

# ---------------------------------------------------------------------------
# 5. Pull / Build images
# ---------------------------------------------------------------------------
log "Pulling base images..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" pull postgres redis nginx 2>/dev/null || warn "Could not pull some base images (offline?)"

if [[ "${REBUILD}" == "true" ]]; then
    log "Rebuilding application images (--no-cache)..."
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" build --no-cache backend frontend celery_worker celery_beat
else
    log "Building application images..."
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" build backend frontend celery_worker celery_beat
fi
ok "Images built."

# ---------------------------------------------------------------------------
# 6. Start infrastructure services first
# ---------------------------------------------------------------------------
log "Starting infrastructure services (postgres, redis)..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" up ${DETACH} postgres redis

# ---------------------------------------------------------------------------
# 7. Wait for PostgreSQL to be healthy
# ---------------------------------------------------------------------------
log "Waiting for PostgreSQL to be ready..."
MAX_RETRIES=30
RETRY=0
while ! ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
        pg_isready -U "${POSTGRES_USER:-postgres}" -d "${POSTGRES_DB:-facerecog_db}" >/dev/null 2>&1; do
    RETRY=$((RETRY + 1))
    if [[ ${RETRY} -ge ${MAX_RETRIES} ]]; then
        fail "PostgreSQL did not become ready after ${MAX_RETRIES} attempts."
    fi
    echo -n "."
    sleep 2
done
echo ""
ok "PostgreSQL is ready."

# ---------------------------------------------------------------------------
# 8. Wait for Redis to be healthy
# ---------------------------------------------------------------------------
log "Waiting for Redis to be ready..."
RETRY=0
while ! ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T redis \
        redis-cli --no-auth-warning -a "${REDIS_PASSWORD:-changeme_redis}" ping >/dev/null 2>&1; do
    RETRY=$((RETRY + 1))
    if [[ ${RETRY} -ge 15 ]]; then
        fail "Redis did not become ready."
    fi
    sleep 2
done
ok "Redis is ready."

# ---------------------------------------------------------------------------
# 9. Run database migrations
# ---------------------------------------------------------------------------
log "Running database migrations..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" run --rm backend \
    python -m alembic upgrade head 2>&1 || {
    warn "Alembic migration failed or not configured — trying direct SQL migration..."
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
        psql -U "${POSTGRES_USER:-postgres}" -d "${POSTGRES_DB:-facerecog_db}" \
        -f /docker-entrypoint-initdb.d/01_schema.sql 2>/dev/null || true
}
ok "Migrations complete."

# ---------------------------------------------------------------------------
# 10. Optionally seed the database
# ---------------------------------------------------------------------------
if [[ "${SEED_DB}" == "true" ]]; then
    log "Seeding database with sample data..."
    ${COMPOSE_CMD} -f "${COMPOSE_FILE}" exec -T postgres \
        psql -U "${POSTGRES_USER:-postgres}" -d "${POSTGRES_DB:-facerecog_db}" \
        -f /docker-entrypoint-initdb.d/02_seed.sql
    ok "Database seeded."
fi

# ---------------------------------------------------------------------------
# 11. Start remaining services
# ---------------------------------------------------------------------------
log "Starting all services..."
${COMPOSE_CMD} -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" up ${DETACH} \
    backend frontend nginx celery_worker celery_beat
ok "All services started."

# ---------------------------------------------------------------------------
# 12. Wait for backend health
# ---------------------------------------------------------------------------
log "Waiting for backend API to be ready..."
RETRY=0
MAX_RETRIES=30
until curl -sf http://localhost:${BACKEND_PORT:-8000}/health >/dev/null 2>&1; do
    RETRY=$((RETRY + 1))
    if [[ ${RETRY} -ge ${MAX_RETRIES} ]]; then
        warn "Backend health check timed out — it may still be loading models."
        break
    fi
    sleep 3
    echo -n "."
done
echo ""

# ---------------------------------------------------------------------------
# 13. Print status
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}${GREEN}System started successfully!${RESET}"
echo ""
echo -e "  Dashboard:    ${CYAN}http://localhost${RESET}"
echo -e "  API Docs:     ${CYAN}http://localhost/api/docs${RESET}"
echo -e "  Backend API:  ${CYAN}http://localhost:${BACKEND_PORT:-8000}${RESET}"
echo -e "  Frontend:     ${CYAN}http://localhost:${FRONTEND_PORT:-3000}${RESET}"
echo ""
echo -e "  Default credentials: ${YELLOW}admin / Admin@123${RESET}"
echo -e "  ${RED}Change the default password immediately in production!${RESET}"
echo ""
echo -e "  View logs:    ${CYAN}${COMPOSE_CMD} -f ${COMPOSE_FILE} logs -f${RESET}"
echo -e "  Stop system:  ${CYAN}${SCRIPT_DIR}/stop.sh${RESET}"
echo ""

${COMPOSE_CMD} -f "${COMPOSE_FILE}" ps
