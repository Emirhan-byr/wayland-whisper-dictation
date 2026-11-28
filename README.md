# Wayland Whisper Dictation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Wayland Native](https://img.shields.io/badge/Display-Wayland-007ACC.svg)](https://wayland.freedesktop.org/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Privacy-First](https://img.shields.io/badge/Privacy-100%25%20Offline-2EA44F.svg)](#security--minimal-attack-surface-architecture)
[![Distros](https://img.shields.io/badge/Distros-Fedora%20%7C%20Debian%20%7C%20Arch-8957E5.svg)](#installation)

An open-source, offline, privacy-first, minimal-footprint voice dictation toggle for Linux Wayland desktops (designed primarily for Fedora GNOME and portable across major Linux distributions).

Press a single keyboard shortcut to start speaking, press it again to stop, and paste your transcribed text anywhere with `Ctrl+V`.

---

## Features

- **100% Offline Transcription:** Powered by [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) with bundled Silero VAD filtering—no cloud APIs, no API keys, and no audio ever leaves your machine.
- **Zero-Privilege Wayland Design:** Copies transcribed UTF-8 text directly to the Wayland clipboard via `wl-copy` without keystroke injection or elevated system permissions.
- **Single-Shortcut Toggle (`SIGUSR1`):** First shortcut press captures 16 kHz mono audio; second press sends `SIGUSR1` via `$XDG_RUNTIME_DIR/wayland-whisper.pid` (falling back to `/tmp/wayland-whisper-<uid>.pid` if unset) to stop recording and transcribe immediately.
- **Zero-Daemon, Low-Latency Preload:** Keeps 0 MB idle RAM between runs—no persistent background service—while preloading the Whisper model in a background daemon thread during recording so model initialization overlaps with your speech.
- **Non-Stacking GNOME Notifications:** Uses `notify-send` with `x-canonical-private-synchronous:wayland-whisper` so status banners (`Listening...` -> `Transcribing...` -> `Copied to Clipboard (Ctrl+V)`) replace each other cleanly in GNOME's top-center banner.
- **Self-Initializing Configuration:** Automatically generates `~/.config/wayland-whisper/config.json` on first run while keeping local dependencies isolated inside `.venv/`.

---

## Security & Minimal-Attack-Surface Architecture

Many Linux dictation tools rely on synthetic input injection (`ydotool`, `wtype`, `/dev/uinput`), custom overlay toolkits (`gtk4-layer-shell`), persistent root daemons, or adding the user to the privileged `input` group (which exposes raw keyboard events across the entire session).

`wayland-whisper-dictation` deliberately rejects all of those:

| Component | This Project | Why |
| :--- | :--- | :--- |
| **Privilege Level** | Standard unprivileged user | No root daemons, no `uinput`, and no `input` group membership required. |
| **Input Surface** | Clipboard-only (`wl-copy`) | You stay in full control of when and where text is pasted (`Ctrl+V`), eliminating accidental keystrokes into terminals or privileged windows. |
| **UI Layer** | Native `notify-send` only | Zero custom GUI windows, zero overlay layers (`gtk4-layer-shell`), and zero background tray bloat. |
| **Ephemeral Audio** | `0600` temp WAV in `$XDG_RUNTIME_DIR` (`tmpfs`), unlinked in `finally` | Recorded audio stays in RAM (`tmpfs`, never touching disk when `$XDG_RUNTIME_DIR` is available), is readable only by your UID, and is deleted immediately after transcription (or cancellation). Falls back to `/tmp` only if `XDG_RUNTIME_DIR` is unset. |
| **PID Lock Safety** | `O_CREAT \| O_EXCL \| O_NOFOLLOW` in `$XDG_RUNTIME_DIR` (or per-UID `/tmp`) + `/proc/<pid>/cmdline` verification | Eliminates multi-user `/tmp` lockfile collisions, prevents symlink attacks, and avoids signaling an unrelated recycled PID. |
| **Log & Banner Hygiene** | Metadata only | Logs and desktop notifications never print or store raw dictated text. |

---

## How It Works

```text
[Shortcut Press 1]
   └─> src/dictate.py creates $XDG_RUNTIME_DIR/wayland-whisper.pid (0600)
   └─> notify-send: "Listening..."
   ├─> sounddevice captures 16 kHz mono int16 PCM in memory
   └─> background daemon thread preloads faster-whisper concurrently (0 MB idle RAM between runs)

[Shortcut Press 2]
   └─> Second dictate.py instance verifies /proc/<pid>/cmdline
   └─> Sends SIGUSR1 to active recorder and exits immediately
   └─> First instance stops recording, writes 0600 WAV in $XDG_RUNTIME_DIR (tmpfs)
   └─> notify-send: "Transcribing..."
   └─> Preloaded faster-whisper model transcribes offline immediately (with Silero VAD)
   └─> wl-copy stores UTF-8 text on the Wayland clipboard
   └─> Temporary WAV and PID files are deleted in finally
   └─> notify-send: "Copied to Clipboard (Ctrl+V)"
```

---

## Installation

### Prerequisites

Only three lightweight user-space system packages are needed alongside Python 3.9+ (`venv`):

| Distribution | Package Manager | Installed Packages |
| :--- | :--- | :--- |
| **Fedora / RHEL** | `dnf` | `wl-clipboard`, `portaudio`, `libnotify`, `python3` |
| **Debian / Ubuntu** | `apt` | `wl-clipboard`, `libportaudio2`, `libnotify-bin`, `python3-venv` |
| **Arch Linux** | `pacman` | `wl-clipboard`, `portaudio`, `libnotify`, `python` |

### Quick Install

```bash
git clone https://github.com/Emirhan-byr/wayland-whisper-dictation.git
cd wayland-whisper-dictation
./install.sh
```

`install.sh` automatically:
1. Detects `dnf`, `apt-get`, or `pacman` and installs the minimal user-space tools (`wl-clipboard`, `portaudio`, `libnotify`).
2. Creates a local virtual environment at `./.venv` and installs `requirements.txt` (`faster-whisper`, `sounddevice`, `numpy`, `scipy`).
3. Initializes `~/.config/wayland-whisper/config.json` (if not already present).
4. Prints the exact `.venv/bin/python` command path to paste into GNOME Custom Shortcuts.

To skip distro package installation (for example, if dependencies are already installed):

```bash
./install.sh --skip-system-deps
```

---

## GNOME Custom Shortcut Setup

After running `./install.sh`:

1. Open **Settings** -> **Keyboard** -> **Keyboard Shortcuts** -> **View and Customize Shortcuts** -> **Custom Shortcuts**.
2. Click **+** (Add Shortcut).
3. Set:
   - **Name:** `Wayland Whisper Dictation`
   - **Command:** `"<repo-path>/.venv/bin/python" "<repo-path>/src/dictate.py"` *(copy the exact quoted command printed by `./install.sh`)*
   - **Shortcut:** Choose a convenient binding such as `F9`, `Super+Alt+D`, or `Ctrl+Alt+Space` (avoid `Super+D`, which conflicts with GNOME/Ubuntu's Show Desktop shortcut).

> **Tip for Sway / Hyprland users:** You can bind the exact same command directly in your compositor config:
> - **Sway:** `bindsym $mod+Alt+d exec "/path/to/wayland-whisper-dictation/.venv/bin/python" "/path/to/wayland-whisper-dictation/src/dictate.py"`
> - **Hyprland:** `bind = $mainMod ALT, D, exec, "/path/to/wayland-whisper-dictation/.venv/bin/python" "/path/to/wayland-whisper-dictation/src/dictate.py"`

> **First-Run Model Download:** On your very first dictation run, `faster-whisper` downloads the configured CTranslate2 model once to `~/.cache/huggingface/hub`. All subsequent dictations run 100% offline.

---

## Configuration

Configuration lives at `~/.config/wayland-whisper/config.json` (respecting `XDG_CONFIG_HOME`). It is generated automatically on first run or via `./install.sh`. See [`config.example.json`](config.example.json) for a documented template.

```json
{
  "model_size": "small",
  "language": "auto",
  "device": "cpu",
  "compute_type": "int8",
  "cpu_threads": 0,
  "beam_size": 2
}
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `model_size` | `"small"` | Whisper model (`tiny`, `base`, `small`, `medium`, `large-v3`, `distil-large-v3`) or path to a local CTranslate2 model directory. |
| `language` | `"auto"` | Automatic multilingual detection by default (`"auto"` or `null`). Set an ISO-639-1 language code (`"tr"`, `"en"`, `"de"`, etc.) for faster and stricter single-language dictation. |
| `device` | `"cpu"` | Inference backend: `"cpu"`, `"cuda"`, or `"auto"`. |
| `compute_type` | `"int8"` | Quantization mode: `"int8"` (fast & low-RAM on CPU), `"float16"` (GPU), `"int8_float16"`, or `"float32"`. |
| `cpu_threads` | `0` | Number of CPU threads used by CTranslate2 (`>= 0`). `0` auto-detects unique physical CPU cores (capped at 8); set a positive integer to override. |
| `beam_size` | `2` | Beam search width (`>= 1`). Lower values such as `2` cut CPU transcription latency significantly versus `5` with negligible accuracy loss. |

---

## Verification & Troubleshooting

Run the built-in environment check to verify `wl-copy`, `notify-send`, configuration parsing, and PortAudio microphone detection:

```bash
./.venv/bin/python src/dictate.py --check
```

Useful CLI flags:

```bash
./.venv/bin/python src/dictate.py --init-config   # Create default config if missing
./.venv/bin/python src/dictate.py --config /path/to/config.json
./.venv/bin/python src/dictate.py --verbose       # Enable debug logs
```

- **No input device detected:** Verify your PipeWire/PulseAudio microphone source is active (`wpctl status` or `pactl list sources short`) and ensure `portaudio` is installed.
- **Shortcut presses do not appear to trigger:** Check `journalctl --user -xe` for GNOME shortcut execution logs, and confirm the shortcut command uses the absolute path to both `.venv/bin/python` and `src/dictate.py`.

---

## Uninstallation

Remove the local `.venv` and clean up any active PID or temporary WAV files:

```bash
./uninstall.sh
```

To also delete `~/.config/wayland-whisper` non-interactively:

```bash
./uninstall.sh --purge --yes
```

System packages (`wl-clipboard`, `portaudio`, `libnotify`) and cached models in `~/.cache/huggingface` are preserved so other tools are unaffected. Remove the GNOME Custom Shortcut manually in Settings.

---

## AI-Assisted Development / Vibe Coding Disclaimer

This codebase was generated via AI-assisted development ("vibe coding") under human architectural direction and security auditing. Although the architecture, POSIX signal handling, temporary file permissions, and minimal-privilege boundaries were explicitly reviewed and tested, users and contributors are encouraged to inspect [`src/dictate.py`](src/dictate.py), [`install.sh`](install.sh), and [`uninstall.sh`](uninstall.sh) independently before deploying in sensitive environments.

---

## License

Licensed under the [MIT License](LICENSE).
