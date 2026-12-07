#!/bin/bash
export DISPLAY=:0
export WAYLAND_DISPLAY=wayland-1
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
export MOZ_ENABLE_WAYLAND=1
LOG="$HOME/development/university/11-785/molly/logs/open_zen.log"
mkdir -p "$(dirname "$LOG")"
echo "[$(date -Is)] open_zen invoked with: $1" >> "$LOG"
printf '%s' "$1" > $HOME/development/university/11-785/molly/logs/colab_url.txt
printf '%s' "$1" | /usr/bin/wl-copy 2>/dev/null &
/usr/bin/notify-send "Colab MCP Ready" "Opened in Zen Browser & copied URL to clipboard" 2>/dev/null &
/usr/bin/zen-browser --new-tab "$1" >> "$LOG" 2>&1
echo "[$(date -Is)] zen-browser exited $?" >> "$LOG"
