#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<USAGE
usage: deploy/provision.sh STEP...
steps (run on the Pi, from ~/hrd2, in this order):
  packages     apt packages (espeak-ng, portaudio, SDL2, i2c-tools)
  python       uv + Python 3.11 venv + ibot[robot]; reports whether pygame can open kmsdrm
  pygame-src   rebuild pygame-ce against the system SDL2 (only if kmsdrm is missing from the wheel)
  models       speech models (--group pi) and PDF import assets
  npu          RKLLM runtime + Qwen3.5-4B .rkllm (5.6 GB)
  groups       add this user to video/render/input/audio/i2c; udev rule for /dev/i2c-*
  services     install hrd2, hrd2-npu, hrd2-perf systemd units and the boot guard (enabled, not started)
  desktop-face run the face in the desktop (X11) instead of kmsdrm; stops PulseAudio holding the audio devices
  safeguards   commit the disk every 5 s (not 600) so logs and deploys survive power cuts
  console-boot boot to the console (multi-user.target); undo: sudo systemctl set-default graphical.target
  all          packages python models npu groups services
USAGE
  exit 2
}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
BUNDLE=$ROOT/bundle
OFFLINE_PKGS="libportaudio2 espeak-ng i2c-tools avahi-daemon libnss-mdns"

step_packages() {
  if [[ -d $BUNDLE ]]; then
    if compgen -G "$BUNDLE/debs/*.deb" >/dev/null; then sudo dpkg -i "$BUNDLE"/debs/*.deb; fi
    for p in $OFFLINE_PKGS; do dpkg -s "$p" >/dev/null 2>&1 && echo "ok       $p" || echo "MISSING  $p (run deploy/fetch-debs.sh from the Mac)"; done
    return
  fi
  sudo apt-get update
  sudo apt-get install -y espeak-ng libportaudio2 libasound2-dev i2c-tools python3-dev build-essential \
    libsdl2-dev libsdl2-ttf-dev libsdl2-image-dev libdrm-dev libgbm-dev libfreetype6-dev curl rsync \
    avahi-daemon libnss-mdns ninja-build
}

step_python() {
  if [[ -d $BUNDLE ]]; then
    local py=$HOME/.local/share/hrd2-python
    if [[ ! -x $py/bin/python3.11 ]]; then
      mkdir -p "$py"
      tar -xzf "$BUNDLE"/python/cpython-3.11.*-aarch64-unknown-linux-gnu-install_only.tar.gz -C "$py" --strip-components 1
    fi
    [[ -x .venv/bin/python ]] || "$py/bin/python3.11" -m venv .venv
    .venv/bin/python -m pip install --no-index --find-links "$BUNDLE/wheels" -r "$BUNDLE/requirements.offline.txt"
    .venv/bin/python -m pip install --no-index --find-links "$BUNDLE/wheels" --no-deps -e .
    check_kmsdrm || true
    return
  fi
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv venv --allow-existing --python 3.11 .venv
  uv pip install --python .venv -e ".[robot]"
  check_kmsdrm || true
}

check_kmsdrm() {
  SDL_VIDEODRIVER=kmsdrm .venv/bin/python -c "import pygame; pygame.display.init(); s = pygame.display.set_mode((800, 480), pygame.FULLSCREEN); s.fill((10, 14, 26)); pygame.display.flip(); print('pygame', pygame.version.ver, 'SDL', pygame.get_sdl_version(), 'driver', pygame.display.get_driver(), s.get_size()); pygame.quit()" \
    || { echo "kmsdrm failed: if a desktop is running it holds the display (boot to console first); if the error says the driver is unavailable, run: deploy/provision.sh pygame-src"; return 1; }
}

step_pygame_src() {
  uv pip install --python .venv --reinstall --no-binary pygame-ce "pygame-ce>=2.5"
  check_kmsdrm
}

step_models() {
  .venv/bin/python tools/fetch_models.py --group pi
  .venv/bin/python tools/fetch_pdfjs.py
}

step_npu() {
  .venv/bin/python tools/fetch_models.py --group npu
  sudo install -m 0644 models/rkllm/librkllmrt.so /usr/lib/librkllmrt.so
  sudo ldconfig
  if [[ -r /sys/kernel/debug/rknpu/version ]]; then sudo cat /sys/kernel/debug/rknpu/version; else sudo cat /sys/kernel/debug/rknpu/version 2>/dev/null || dmesg | grep -i rknpu | tail -3 || true; fi
}

step_groups() {
  getent group i2c >/dev/null || sudo groupadd --system i2c
  echo 'KERNEL=="i2c-[0-9]*", GROUP="i2c", MODE="0660"' | sudo tee /etc/udev/rules.d/60-hrd2-i2c.rules >/dev/null
  sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=i2c-dev || true
  for g in video render input audio i2c; do
    getent group "$g" >/dev/null && sudo usermod -aG "$g" "$USER"
  done
  echo "groups updated; log out and back in (or reboot) for them to apply"
}

step_services() {
  for unit in hrd2 hrd2-npu hrd2-perf; do
    sed -e "s|@USER@|$USER|g" -e "s|@ROOT@|$ROOT|g" "deploy/$unit.service" \
      | sudo tee "/etc/systemd/system/$unit.service" >/dev/null
  done
  sudo install -m 0755 deploy/perf.sh /usr/local/bin/hrd2-perf
  sudo install -m 0755 deploy/boot-guard.sh /usr/local/bin/hrd2-boot-guard
  sudo systemctl daemon-reload
  sudo systemctl enable hrd2.service
  echo "hrd2 enabled; start with: sudo systemctl start hrd2"
  echo "hrd2-npu and hrd2-perf are installed but off: enable them only on a wall supply (perf pins every clock at maximum)"
}

step_desktop_face() {
  sudo mkdir -p /etc/systemd/system/hrd2.service.d
  sed -e "s|@HOME@|$HOME|g" deploy/hrd2-x11.conf | sudo tee /etc/systemd/system/hrd2.service.d/x11.conf >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl set-default graphical.target
  mkdir -p "$HOME/.config/pulse" && echo "autospawn = no" >"$HOME/.config/pulse/client.conf"
  XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user mask --now pulseaudio.socket pulseaudio.service || true
  echo "face runs on the desktop's display :0 from the next start of hrd2"
}

step_safeguards() {
  sudo sed -i -E 's/commit=[0-9]+/commit=5/' /etc/fstab
  sudo mount -o remount,commit=5 /
  findmnt -no OPTIONS /
}

step_console_boot() {
  sudo systemctl set-default multi-user.target
  echo "next boot is console-only; undo with: sudo systemctl set-default graphical.target"
}

[[ $# -ge 1 ]] || usage
for step in "$@"; do
  case $step in
    packages) step_packages ;;
    python) step_python ;;
    pygame-src) step_pygame_src ;;
    models) step_models ;;
    npu) step_npu ;;
    groups) step_groups ;;
    services) step_services ;;
    desktop-face) step_desktop_face ;;
    safeguards) step_safeguards ;;
    console-boot) step_console_boot ;;
    all) step_packages; step_python; step_models; step_npu; step_groups; step_services ;;
    *) usage ;;
  esac
done
