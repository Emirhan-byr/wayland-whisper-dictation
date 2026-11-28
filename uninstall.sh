#!/usr/bin/env bash
# Clean removal script for wayland-whisper-dictation.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
CONFIG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/wayland-whisper"
FALLBACK_PID_FILE="/tmp/wayland-whisper-$(id -u).pid"

PURGE_CONFIG=false
ASSUME_YES=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --purge       Also remove configuration directory (${CONFIG_DIR})
  -y, --yes     Non-interactive mode (skip confirmation prompts)
  -h, --help    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --purge)
            PURGE_CONFIG=true
            shift
            ;;
        -y|--yes)
            ASSUME_YES=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

log_info() {
    printf '[uninstall] %s\n' "$1"
}

stop_running_instance_at() {
    local pid_file="$1"

    if [[ -L "${pid_file}" ]]; then
        if [[ -O "${pid_file}" ]]; then
            log_info "Removing symlink at ${pid_file}."
            rm -f "${pid_file}"
        fi
        return
    fi

    if [[ ! -f "${pid_file}" ]] || [[ ! -O "${pid_file}" ]]; then
        return
    fi

    local pid
    pid="$(tr -d '[:space:]' < "${pid_file}")"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && [[ -r "/proc/${pid}/cmdline" ]]; then
        if tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -q "dictate.py"; then
            log_info "Stopping running dictation process (PID ${pid})..."
            kill -TERM "${pid}" 2>/dev/null || true
            sleep 0.2
        fi
    fi

    rm -f "${pid_file}"
}

if [[ -n "${XDG_RUNTIME_DIR:-}" && -d "${XDG_RUNTIME_DIR}" ]]; then
    stop_running_instance_at "${XDG_RUNTIME_DIR}/wayland-whisper.pid"
    find "${XDG_RUNTIME_DIR}" -maxdepth 1 -user "$(id -u)" -name 'wayland-whisper-*.wav' -type f -delete 2>/dev/null || true
fi

stop_running_instance_at "${FALLBACK_PID_FILE}"

# Remove any orphaned ephemeral WAV recordings owned by the current user in /tmp fallback.
find /tmp -maxdepth 1 -user "$(id -u)" -name 'wayland-whisper-*.wav' -type f -delete 2>/dev/null || true

if [[ -d "${VENV_DIR}" ]]; then
    log_info "Removing virtual environment at ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
else
    log_info "Virtual environment ${VENV_DIR} not found; skipping."
fi

if [[ -d "${CONFIG_DIR}" ]]; then
    remove_cfg=false
    if [[ "${PURGE_CONFIG}" == true ]]; then
        remove_cfg=true
    elif [[ "${ASSUME_YES}" == false && -t 0 ]]; then
        read -r -p "Remove configuration directory ${CONFIG_DIR}? [y/N]: " reply
        if [[ "${reply}" =~ ^[Yy]$ ]]; then
            remove_cfg=true
        fi
    fi

    if [[ "${remove_cfg}" == true ]]; then
        log_info "Removing configuration directory ${CONFIG_DIR}..."
        rm -rf "${CONFIG_DIR}"
    else
        log_info "Preserved configuration directory at ${CONFIG_DIR} (use --purge to remove)."
    fi
fi

echo ""
echo "Uninstall complete."
echo "Note:"
echo "  - System packages (wl-clipboard, portaudio, libnotify) were left installed."
echo "  - Cached HuggingFace Whisper models in ~/.cache/huggingface were preserved."
echo "  - Please remove the Wayland Whisper entry manually from GNOME Custom Shortcuts."
