#!/usr/bin/env bash
# Distro-agnostic installer for wayland-whisper-dictation.
# Installs only minimal user-space dependencies (wl-clipboard, portaudio, libnotify),
# sets up a local Python virtual environment, and initializes user config.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
CONFIG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/wayland-whisper"
CONFIG_FILE="${CONFIG_DIR}/config.json"
ENTRY_SCRIPT="${SCRIPT_DIR}/src/dictate.py"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"

SKIP_SYSTEM_DEPS=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --skip-system-deps   Skip distro package installation (wl-clipboard, portaudio, libnotify)
  -h, --help           Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-system-deps)
            SKIP_SYSTEM_DEPS=true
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
    printf '[install] %s\n' "$1"
}

log_warn() {
    printf '[install] Warning: %s\n' "$1" >&2
}

run_privileged() {
    if [[ "${EUID}" -eq 0 ]]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "Error: Root privileges or 'sudo' are required to run: $*" >&2
        exit 1
    fi
}

install_system_dependencies() {
    if command -v dnf >/dev/null 2>&1; then
        log_info "Detected dnf (Fedora/RHEL). Installing minimal user-space packages..."
        run_privileged dnf install -y wl-clipboard portaudio libnotify python3
    elif command -v apt-get >/dev/null 2>&1; then
        log_info "Detected apt-get (Debian/Ubuntu). Installing minimal user-space packages..."
        run_privileged apt-get update
        run_privileged apt-get install -y wl-clipboard libportaudio2 libnotify-bin python3-venv
    elif command -v pacman >/dev/null 2>&1; then
        log_info "Detected pacman (Arch Linux). Installing minimal user-space packages..."
        run_privileged pacman -S --needed --noconfirm wl-clipboard portaudio libnotify python
    else
        log_warn "No supported package manager (dnf, apt-get, pacman) detected."
        echo "Please install the following user-space packages manually:"
        echo "  - wl-clipboard (provides wl-copy)"
        echo "  - portaudio    (audio capture library)"
        echo "  - libnotify    (provides notify-send)"
        echo "  - python3      (Python 3.9+ with venv module)"
        if ! command -v python3 >/dev/null 2>&1; then
            echo "Error: python3 was not found on PATH." >&2
            exit 1
        fi
    fi
}

if [[ "${SKIP_SYSTEM_DEPS}" == false ]]; then
    install_system_dependencies
else
    log_info "Skipping system package installation (--skip-system-deps)."
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is required but was not found on PATH." >&2
    exit 1
fi

if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
    echo "Error: Missing requirements file at ${REQUIREMENTS_FILE}" >&2
    exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    log_info "Creating local Python virtual environment at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
else
    log_info "Using existing virtual environment at ${VENV_DIR}."
fi

log_info "Installing Python dependencies from requirements.txt..."
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REQUIREMENTS_FILE}"

chmod +x "${ENTRY_SCRIPT}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
    log_info "Initializing default configuration at ${CONFIG_FILE}..."
    "${VENV_DIR}/bin/python" "${ENTRY_SCRIPT}" --init-config
else
    log_info "Preserving existing configuration at ${CONFIG_FILE}."
fi

log_info "Running environment check..."
"${VENV_DIR}/bin/python" "${ENTRY_SCRIPT}" --check || log_warn "Environment check reported issues (see above)."

echo ""
echo "========================================================================"
echo " Wayland Whisper Dictation installed successfully!"
echo "========================================================================"
echo ""
echo "1. Open GNOME Settings:"
echo "   Settings -> Keyboard -> Keyboard Shortcuts -> View and Customize Shortcuts -> Custom Shortcuts"
echo ""
echo "2. Add a new Custom Shortcut using this exact command:"
echo "   \"${VENV_DIR}/bin/python\" \"${ENTRY_SCRIPT}\""
echo ""
echo "3. Assign a comfortable shortcut (for example: F9, Super+Alt+D, or Ctrl+Alt+Space)."
echo ""
echo "4. Configuration file:"
echo "   ${CONFIG_FILE}"
echo ""
echo "Note: On your first dictation run, faster-whisper will download the"
echo "configured Whisper model once to ~/.cache/huggingface/hub for offline use."
echo "========================================================================"
