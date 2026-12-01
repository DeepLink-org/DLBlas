#!/usr/bin/env bash
set -euo pipefail

# Reproduce the MetaX C500 environment used for the competition on Ubuntu 24.04.
# Prerequisite: the host must be able to resolve repos.metax-tech.com. Some
# rented hosts ship a DHCP resolver that answers nothing; if `getent hosts
# repos.metax-tech.com` is empty, point systemd-resolved at a working server
# before running this script:
#
#   printf '[Resolve]\nDNS=223.5.5.5 119.29.29.29\n' \
#     | sudo tee /etc/systemd/resolved.conf.d/99-dns.conf
#   sudo systemctl restart systemd-resolved

KERNELSWIFT_MACA_VERSION="${KERNELSWIFT_MACA_VERSION:-3.7.2.0}"
KERNELSWIFT_MACA_SERIES="${KERNELSWIFT_MACA_SERIES:-3.7.2}"
KERNELSWIFT_TORCH_VERSION="${KERNELSWIFT_TORCH_VERSION:-2.8.0+metax3.7.2.0}"
KERNELSWIFT_TARGET_USER="${SUDO_USER:-$(id -un)}"
KERNELSWIFT_WORK_DIR="${KERNELSWIFT_WORK_DIR:-/home/${KERNELSWIFT_TARGET_USER}/work}"
KERNELSWIFT_VENV="${KERNELSWIFT_VENV:-${KERNELSWIFT_WORK_DIR}/.venv}"

# Ubuntu's unattended-upgrades holds the dpkg lock for the whole first-boot
# upgrade backlog, which starves the SDK install. Stop it for the duration.
sudo systemctl stop unattended-upgrades.service 2>/dev/null || true
sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
while sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 5; done

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates curl gnupg make g++ python3-venv python3.12-dev

curl -fsSL https://repos.metax-tech.com/public.gpg.key \
    | sudo gpg --dearmor --yes \
        -o /usr/share/keyrings/metax-archive-keyring.gpg

echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/metax-archive-keyring.gpg] https://repos.metax-tech.com/r/maca-sdk-deb/ stable main' \
    | sudo tee /etc/apt/sources.list.d/maca-sdk-deb.list >/dev/null

sudo apt-get update
# ~9 GB of packages; on a cold host this is the long step.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    "maca_sdk=${KERNELSWIFT_MACA_VERSION}"

mkdir -p "${KERNELSWIFT_WORK_DIR}"
python3 -m venv "${KERNELSWIFT_VENV}"
"${KERNELSWIFT_VENV}/bin/python" -m pip install --upgrade \
    pip setuptools wheel \
    -i https://repos.metax-tech.com/r/maca-pypi/simple \
    --trusted-host repos.metax-tech.com
"${KERNELSWIFT_VENV}/bin/python" -m pip install \
    "torch==${KERNELSWIFT_TORCH_VERSION}" numpy \
    -i https://repos.metax-tech.com/r/maca-pypi/simple \
    --trusted-host repos.metax-tech.com

# GPU device nodes are owned by these groups on the competition host.
sudo usermod -aG video,render "${KERNELSWIFT_TARGET_USER}"

cat <<EOF

Installed MACA ${KERNELSWIFT_MACA_VERSION} and torch ${KERNELSWIFT_TORCH_VERSION}.
Log out and back in once so the video/render group change takes effect, then run:

  export MACA_PATH=/opt/maca-${KERNELSWIFT_MACA_SERIES}/
  export LD_LIBRARY_PATH=/opt/maca-${KERNELSWIFT_MACA_SERIES}/mxgpu_llvm/lib:/opt/maca-${KERNELSWIFT_MACA_SERIES}/lib:\${LD_LIBRARY_PATH:-}
  source ${KERNELSWIFT_VENV}/bin/activate
  python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
EOF
