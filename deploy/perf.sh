#!/usr/bin/env bash
set -u
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo performance > "$p/scaling_governor" 2>/dev/null || true
done
for d in /sys/class/devfreq/*; do
  [[ -w $d/governor ]] && echo performance > "$d/governor" 2>/dev/null || true
done
for p in /sys/devices/system/cpu/cpufreq/policy* /sys/class/devfreq/*; do
  printf '%s %s %s\n' "$p" "$(cat "$p/scaling_governor" 2>/dev/null || cat "$p/governor" 2>/dev/null)" \
    "$(cat "$p/scaling_cur_freq" 2>/dev/null || cat "$p/cur_freq" 2>/dev/null)"
done
