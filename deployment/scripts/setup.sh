#!/usr/bin/env bash
# ============================================================
# FaceGait AI Surveillance — One-Click Setup Script
# ============================================================
set -euo pipefail

RESET='\033[0m'
BOLD='\033[1m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*"; exit 1; }

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo -e "${BOLD}${CYAN}"
echo "╔════════════════════════════════════════════╗"
echo "║   FaceGait AI Surveillance System Setup   ║"
echo "║   MCA Major Project — Deep Learning AI    ║"
echo "╚════════════════════════════════════════════╝"
echo -e "${RESET}"

# ── Check requirements ──────────────────────────────────────
check_command() {
    command -v "$1" &>/dev/null || error "$1 is not installed. Please install it first."
    success "$1 found: $(command -v $1)"
}

info "Checking prerequisites..."
check_command docker
check_command docker-compose
check_command python3
check_command node
check_command npm

PYTHON_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
NODE_VER=$(node --version | tr -d v)
info "Python: $PYTHON_VER | Node: $NODE_VER"

# ── Environment file ─────────────────────────────────────────
if [[ ! -f "$PROJECT_ROOT/.env" ]]; then
    info "Creating .env from .env.example..."
    cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
    # Generate a random SECRET_KEY
    SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))")
    sed -i "s/your-secret-key-change-in-production-minimum-32-chars/$SECRET/" "$PROJECT_ROOT/.env"
    success ".env created with random SECRET_KEY"
else
    warn ".env already exists — skipping"
fi

# ── Create required directories ──────────────────────────────
info "Creating required directories..."
mkdir -p "$PROJECT_ROOT"/{uploads,models/face,models/gait,models/fusion,logs,datasets/{lfw,casia-b,custom}}
success "Directories created"

# ── Docker build & start ─────────────────────────────────────
info "Building Docker images (this may take 5-10 minutes)..."
cd "$PROJECT_ROOT"
docker-compose -f deployment/docker-compose.yml build --no-cache

info "Starting services..."
docker-compose -f deployment/docker-compose.yml up -d

# ── Wait for PostgreSQL ──────────────────────────────────────
info "Waiting for PostgreSQL to be ready..."
MAX_WAIT=60
WAITED=0
until docker-compose -f deployment/docker-compose.yml exec -T postgres pg_isready -U postgres -d facerecog_db &>/dev/null; do
    sleep 2
    WAITED=$((WAITED + 2))
    [[ $WAITED -ge $MAX_WAIT ]] && error "PostgreSQL did not start within ${MAX_WAIT}s"
    echo -n "."
done
echo ""
success "PostgreSQL is ready"

# ── Database setup ───────────────────────────────────────────
info "Running database schema..."
docker-compose -f deployment/docker-compose.yml exec -T postgres psql -U postgres -d facerecog_db \
    -f /docker-entrypoint-initdb.d/01_schema.sql 2>/dev/null || true

info "Running seed data..."
docker-compose -f deployment/docker-compose.yml exec -T postgres psql -U postgres -d facerecog_db \
    -f /docker-entrypoint-initdb.d/02_seed.sql 2>/dev/null || true

success "Database initialized"

# ── Summary ──────────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}╔════════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}${GREEN}║          System Started Successfully!     ║${RESET}"
echo -e "${BOLD}${GREEN}╚════════════════════════════════════════════╝${RESET}"
echo ""
echo -e "  ${CYAN}Frontend:${RESET}  http://localhost:3000"
echo -e "  ${CYAN}Backend:${RESET}   http://localhost:8000"
echo -e "  ${CYAN}API Docs:${RESET}  http://localhost:8000/docs"
echo -e "  ${CYAN}Admin:${RESET}     admin / Admin@123"
echo ""
echo -e "  ${YELLOW}Stop:${RESET}  docker-compose -f deployment/docker-compose.yml down"
echo ""
