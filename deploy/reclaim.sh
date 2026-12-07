#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<USAGE
usage: deploy/reclaim.sh STEP (run on the Pi, from ~/hrd2)
  report                     disk use: biggest folders and packages
  caches                     apt cache, journal, pip/uv/huggingface caches, the installed bundle
  remove [--yes] PATH...     delete folders; refuses system, package-owned and HR-D2 paths
  purge [--yes] PACKAGE...   apt purge + autoremove; refuses if it would remove SSH, network, boot or audio
remove and purge show what they would do unless --yes, and need the backup made by deploy/backup-pi.sh
USAGE
  exit 2
}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MARKER=$HOME/.hrd2-backup
KEEP='^(apt|dpkg|sudo|bash|login|passwd|coreutils|util-linux|mount|e2fsprogs|tar|gzip|zstd|rsync|ca-certificates|tzdata|locales|kmod|udev|dbus.*|systemd.*|libnss-systemd|libpam-systemd|initramfs-tools.*|u-boot.*|linux-.*|.*firmware.*|orangepi-.*|armbian-.*|.*rockchip.*|.*rk3588.*|openssh-.*|network-manager.*|wpasupplicant|dnsmasq-base|iw|wireless-regdb|crda|netplan\.io|iproute2|ifupdown|isc-dhcp-client|avahi-daemon|libnss-mdns|bluez|python3|python3-minimal|python3\.[0-9]+(-minimal)?|libpython3.*|alsa-.*|libasound2.*|pulseaudio.*|pipewire.*|wireplumber|libportaudio2|espeak-ng.*|libespeak-ng.*|i2c-tools|libi2c0|libdrm.*|libgbm.*|libegl.*|libgles.*|libmali.*|mesa-.*|libgl1-mesa-dri)$'

need_backup() {
  [[ -s $MARKER ]] || { echo "no backup yet: run deploy/backup-pi.sh $USER@<this Pi> from the Mac first" >&2; exit 1; }
  echo "backup: $(cat "$MARKER")"
}

step_report() {
  df -h /
  echo "== biggest folders"
  sudo du -xh --max-depth=3 / 2>/dev/null | sort -h | tail -30
  echo "== biggest packages"
  dpkg-query -Wf '${Installed-Size} ${Package}\n' | sort -n | tail -25 | awk '{printf "%6.0f MB  %s\n", $1 / 1024, $2}'
  [[ -s $MARKER ]] && echo "backup: $(cat "$MARKER")" || echo "backup: none yet"
}

step_caches() {
  sudo apt-get clean
  sudo journalctl --vacuum-size=50M
  rm -rf "$HOME/.cache/pip" "$HOME/.cache/uv" "$HOME/.cache/huggingface"
  if [[ -x $ROOT/.venv/bin/python ]]; then
    rm -rf "$ROOT/bundle/wheels" "$ROOT/bundle/python" "$ROOT/bundle/debs"
    echo "removed the installed bundle; resend it with deploy/deploy.sh --bundle before rerunning provision.sh python"
  fi
  df -h /
}

protected() {
  local path=$1
  [[ $path =~ ^/[^/]*$ ]] && return 0
  case $path in
    "$HOME" | "$HOME/.ssh" | "$HOME/.ssh/"* | "$ROOT" | "$ROOT/"* | /boot/* | /etc/* | /var/lib/* | /lib*/* | /bin/* | /sbin/* | /proc/* | /sys/* | /dev/* | /run/*) return 0 ;;
    /usr/local/*) ;;
    /usr/*) return 0 ;;
  esac
  for keep in "$ROOT" "$HOME/.ssh"; do
    [[ $keep == "$path/"* ]] && return 0
  done
  dpkg -S "$path" >/dev/null 2>&1
}

step_remove() {
  local yes=$1; shift
  [[ $# -ge 1 ]] || usage
  need_backup
  local paths=()
  for arg in "$@"; do
    path=$(realpath -e -- "$arg") || { echo "no such path: $arg" >&2; exit 1; }
    if protected "$path"; then echo "refusing: $path is a system, package-owned or HR-D2 path" >&2; exit 1; fi
    paths+=("$path")
  done
  sudo du -sh -- "${paths[@]}"
  if [[ $yes == 1 ]]; then
    sudo rm -rf --one-file-system -- "${paths[@]}"
    df -h /
  else
    echo "dry run; add --yes to delete"
  fi
}

step_purge() {
  local yes=$1; shift
  [[ $# -ge 1 ]] || usage
  need_backup
  keep=$(dpkg-query -Wf '${db:Status-Abbrev} ${Package}\n' | awk '$1 == "ii" {print $2}' | grep -E "$KEEP" || true)
  [[ -z $keep ]] || sudo apt-mark manual $keep >/dev/null
  plan=$(apt-get -s purge --autoremove "$@")
  removed=$(awk '/^(Purg|Remv) / {sub(/:.*/, "", $2); print $2}' <<<"$plan" | sort -u)
  echo "$removed" | paste -sd ' ' -
  grep -E 'freed|newly installed' <<<"$plan" || true
  bad=$(grep -E "$KEEP" <<<"$removed" || true)
  [[ -z $bad ]] || { echo "refusing: this would also remove $(echo "$bad" | paste -sd ' ' -)" >&2; exit 1; }
  if [[ $yes == 1 ]]; then
    sudo apt-get -y purge --autoremove "$@"
    df -h /
  else
    echo "dry run; add --yes to purge"
  fi
}

[[ $# -ge 1 ]] || usage
step=$1; shift
yes=0
if [[ ${1:-} == --yes ]]; then yes=1; shift; fi
case $step in
  report) step_report ;;
  caches) step_caches ;;
  remove) step_remove "$yes" "$@" ;;
  purge) step_purge "$yes" "$@" ;;
  *) usage ;;
esac
