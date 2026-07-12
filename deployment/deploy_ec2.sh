#!/usr/bin/env bash
# ============================================================
# deploy_ec2.sh — Deploy Credit Risk App to AWS EC2
# ============================================================
# Builds the Docker image locally, pushes it to the EC2
# instance, and starts the container.
#
# Prerequisites:
#   - AWS CLI configured with appropriate credentials
#   - SSH key pair for EC2 access
#   - Docker installed locally and on the EC2 instance
#   - Security group allowing inbound on port 8501
#
# Usage:
#   chmod +x deploy_ec2.sh
#   ./deploy_ec2.sh <EC2_HOST> <SSH_KEY_PATH>
#
# Example:
#   ./deploy_ec2.sh ec2-12-34-56-78.compute-1.amazonaws.com ~/.ssh/my-key.pem
#
# Author: Mohammad Sami Kazi
# ============================================================

set -euo pipefail

# ---- Configuration ----
APP_NAME="credit-risk-app"
CONTAINER_NAME="credit-risk-app"
PORT=8501
REMOTE_USER="ec2-user"           # Amazon Linux 2; use "ubuntu" for Ubuntu AMIs
IMAGE_TAR="${APP_NAME}.tar"

# ---- Parse arguments ----
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <EC2_HOST> <SSH_KEY_PATH>"
    echo "Example: $0 ec2-12-34-56-78.compute-1.amazonaws.com ~/.ssh/my-key.pem"
    exit 1
fi

EC2_HOST="$1"
SSH_KEY="$2"

SSH_CMD="ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no ${REMOTE_USER}@${EC2_HOST}"
SCP_CMD="scp -i ${SSH_KEY} -o StrictHostKeyChecking=no"

echo "============================================================"
echo "  Deploying ${APP_NAME} to ${EC2_HOST}"
echo "============================================================"

# ---- Step 1: Build Docker image locally ----
echo ""
echo "[1/5] Building Docker image …"
cd "$(dirname "$0")/.."
docker build -t "${APP_NAME}" -f deployment/Dockerfile .

# ---- Step 2: Save image as tar ----
echo ""
echo "[2/5] Exporting Docker image …"
docker save "${APP_NAME}" -o "${IMAGE_TAR}"
echo "  → Image saved to ${IMAGE_TAR} ($(du -h ${IMAGE_TAR} | cut -f1))"

# ---- Step 3: Transfer to EC2 ----
echo ""
echo "[3/5] Transferring image to EC2 …"
${SCP_CMD} "${IMAGE_TAR}" "${REMOTE_USER}@${EC2_HOST}:~/${IMAGE_TAR}"

# Clean up local tar
rm -f "${IMAGE_TAR}"

# ---- Step 4: Load image on EC2 ----
echo ""
echo "[4/5] Loading image on EC2 …"
${SSH_CMD} << REMOTE_COMMANDS
    # Load the Docker image
    docker load -i ~/${IMAGE_TAR}
    rm -f ~/${IMAGE_TAR}

    # Stop any existing container
    docker stop ${CONTAINER_NAME} 2>/dev/null || true
    docker rm ${CONTAINER_NAME} 2>/dev/null || true
REMOTE_COMMANDS

# ---- Step 5: Start container ----
echo ""
echo "[5/5] Starting container …"
${SSH_CMD} << REMOTE_COMMANDS
    docker run -d \
        --name ${CONTAINER_NAME} \
        --restart unless-stopped \
        -p ${PORT}:${PORT} \
        ${APP_NAME}

    echo ""
    echo "Container status:"
    docker ps --filter "name=${CONTAINER_NAME}" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
REMOTE_COMMANDS

echo ""
echo "============================================================"
echo "  ✅ Deployment complete!"
echo "  🌐 App URL: http://${EC2_HOST}:${PORT}"
echo "============================================================"
echo ""
echo "Useful commands:"
echo "  View logs:     ${SSH_CMD} 'docker logs -f ${CONTAINER_NAME}'"
echo "  Restart:       ${SSH_CMD} 'docker restart ${CONTAINER_NAME}'"
echo "  Stop:          ${SSH_CMD} 'docker stop ${CONTAINER_NAME}'"
