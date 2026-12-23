"""One steady clock for pacing and for measuring delay.

The wall clock can be stepped by time synchronisation while a match runs (seen on WSL2: several seconds, twice a minute),
which would make playback jump and delays meaningless. The kernel's monotonic clock never steps and is shared by every
process and container on the machine. Services spread over several machines would need another way to compare times.
"""
import time

now = time.monotonic

def boot():
    """Changes when the machine restarts, which is when the steady clock starts again from zero."""
    try: return open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError: return ""
