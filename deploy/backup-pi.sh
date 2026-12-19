#!/usr/bin/env bash
set -euo pipefail

TARGET=${1:?usage: deploy/backup-pi.sh USER@HOST}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/pi-backup/full-$(date +%Y%m%d_%H%M%S)
CTL=$(mktemp -d)/ctl
SSH=(ssh -o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=600)
"${SSH[@]}" -fN "$TARGET"
trap '"${SSH[@]}" -O exit "$TARGET" 2>/dev/null' EXIT
remote() { "${SSH[@]}" "$TARGET" "$@"; }

remote "sudo -n true" 2>/dev/null || {
  echo "the Pi needs passwordless sudo for this; on the Pi run: echo \"\$USER ALL=(ALL) NOPASSWD:ALL\" | sudo tee /etc/sudoers.d/hrd2-setup" >&2
  exit 1
}

DISK=$(remote "lsblk -npo PKNAME \$(findmnt -no SOURCE /)")
[[ -n $DISK ]] || { echo "could not find the disk that holds /" >&2; exit 1; }
USED_KB=$(remote "df -Pk / | awk 'NR == 2 {print \$3}'")
FREE_KB=$(df -Pk "$ROOT" | awk 'NR==2{print $4}')
(( FREE_KB > USED_KB )) || { echo "not enough space on the Mac for a backup of ${USED_KB} KB" >&2; exit 1; }
COMPRESS=$(remote "command -v zstd >/dev/null && echo zstd || echo gzip")
if [[ $COMPRESS == zstd ]]; then EXT=tar.zst; PACK="zstd -T0 -3 -q -c"; UNPACK="zstd -dc"; else EXT=tar.gz; PACK="gzip -1 -c"; UNPACK="gzip -dc"; fi
mkdir -p "$OUT"
echo "== backing up $DISK from $TARGET into $OUT"

remote "lsblk -o NAME,SIZE,TYPE,FSTYPE,UUID,MOUNTPOINT $DISK; findmnt -rn; df -h" >"$OUT/layout.txt"
remote "sudo -n sfdisk -d $DISK" >"$OUT/partitions.sfdisk"
remote "dpkg --get-selections" >"$OUT/dpkg-selections.txt"
remote "apt-mark showmanual" >"$OUT/apt-manual.txt"
remote "crontab -l 2>/dev/null; sudo -n crontab -l 2>/dev/null" >"$OUT/crontabs.txt" || true

START=$(remote "cat /sys/block/${DISK##*/}/${DISK##*/}*/start | sort -n | head -1")
remote "sudo -n dd if=$DISK bs=512 count=$START status=none | gzip -c" >"$OUT/before-partitions.img.gz"
echo "  saved the $((START / 2048)) MiB before the first partition (bootloader)"

MOUNTS=$(remote "lsblk -nrpo MOUNTPOINT $DISK | grep '^/' | sort")
for mount in $MOUNTS; do
  name=$( [[ $mount == / ]] && echo root || echo "${mount#/}" | tr / -)
  echo "  archiving $mount"
  set +e
  remote "bash -o pipefail -c 'sudo -n tar --one-file-system --xattrs --acls --numeric-owner --warning=no-file-changed --exclude=./swapfile -C $mount -cpf - . | $PACK'" >"$OUT/$name.$EXT"
  status=$?
  set -e
  (( status <= 1 )) || { echo "archiving $mount failed (exit $status)" >&2; exit 1; }
done

echo "== verifying"
for archive in "$OUT"/*."$EXT"; do
  list=${archive%."$EXT"}.list
  $UNPACK "$archive" | tar -tf - >"$list"
  count=$(wc -l <"$list" | tr -d ' ')
  (( count > 0 )) || { echo "$archive lists no files" >&2; exit 1; }
  echo "  ok $(basename "$archive"): $count entries, $(du -h "$archive" | cut -f1)"
done
grep -qx './etc/os-release' "$OUT/root.list" || { echo "root archive has no ./etc/os-release" >&2; exit 1; }
(cd "$OUT" && shasum -a 256 ./* >SHA256SUMS)
printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(basename "$OUT")" | remote "cat > ~/.hrd2-backup"
du -sh "$OUT"
echo "verified; the Pi may now be cleaned with deploy/reclaim.sh"
