#!/usr/bin/env bash
set -euo pipefail
SSID=${1:-HR-D2}
PASSWORD=${2:?usage: deploy/hotspot.sh SSID PASSWORD [IFACE]   (optional env WIFI_COUNTRY=US)}
IFACE=${3:-$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')}
[[ ${#PASSWORD} -ge 8 ]] || { echo "password must be at least 8 characters" >&2; exit 2; }
iw list 2>/dev/null | grep -q '\* AP$' || echo "warning: iw list does not report AP mode support" >&2

if [[ -n ${WIFI_COUNTRY:-} ]]; then
  sudo iw reg set "$WIFI_COUNTRY"
  echo "options cfg80211 ieee80211_regdom=$WIFI_COUNTRY" | sudo tee /etc/modprobe.d/hrd2-regdom.conf >/dev/null
fi

make_ap() {
  local name=$1 band=$2 channel=$3 priority=$4
  sudo nmcli connection delete "$name" >/dev/null 2>&1 || true
  sudo nmcli connection add type wifi ifname "$IFACE" con-name "$name" autoconnect yes \
    connection.autoconnect-priority "$priority" ssid "$SSID" \
    802-11-wireless.mode ap 802-11-wireless.band "$band" 802-11-wireless.channel "$channel" \
    ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled \
    wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PASSWORD" >/dev/null
}

sudo nmcli connection delete hrd2-hotspot >/dev/null 2>&1 || true
make_ap hrd2-hotspot-2g bg 6 0
make_ap hrd2-hotspot-5g a 36 10

if sudo nmcli --wait 25 connection up hrd2-hotspot-5g && iw dev "$IFACE" info | grep -q 'type AP'; then
  BAND="5 GHz (channel 36); 2.4 GHz stays as the fallback at boot"
else
  echo "5 GHz access point did not start; using 2.4 GHz" >&2
  sudo nmcli connection delete hrd2-hotspot-5g >/dev/null 2>&1 || true
  sudo nmcli --wait 25 connection up hrd2-hotspot-2g
  BAND="2.4 GHz (channel 6)"
fi
iw dev "$IFACE" info | grep -E 'channel|type' || true
nmcli -t -f IP4.ADDRESS device show "$IFACE"
echo "hotspot $SSID up on $IFACE at $BAND; open the website using the QR on the robot screen"
