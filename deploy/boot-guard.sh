#!/usr/bin/env bash
set -u
DIR=/var/lib/hrd2
STATE=$DIR/failed-starts
SAFE=$DIR/safe-mode
LIMIT=${HRD2_GUARD_LIMIT:-2}

count() { local n; n=$(cat "$STATE" 2>/dev/null); [[ $n =~ ^[0-9]+$ ]] && echo "$n" || echo 0; }
save() { mkdir -p "$DIR"; echo "$1" >"$STATE"; sync -f "$STATE" 2>/dev/null; }

case ${1:-} in
  start)
    n=$(count)
    if (( n >= LIMIT )); then
      echo "hrd2 did not stay up for 3 minutes after the last $n starts; starting in safe mode (servos and camera off for this run)" >&2
      mkdir -p "$DIR"; echo "$n" >"$SAFE"; chmod 644 "$SAFE"
    else
      rm -f "$SAFE"
    fi
    save $((n + 1))
    ;;
  stable) save 0; rm -f "$SAFE" ;;
  reset) save 0; rm -f "$SAFE"; echo "boot guard reset" ;;
  status)
    echo "starts that did not last 3 minutes: $(count); safe mode from $LIMIT"
    [[ -e $SAFE ]] && echo "the current run is in safe mode"
    ;;
  *) echo "usage: hrd2-boot-guard start|stable|reset|status" >&2; exit 2 ;;
esac
exit 0
