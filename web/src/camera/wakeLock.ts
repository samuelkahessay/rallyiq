/**
 * Holds a screen Wake Lock while the camera is live so the phone does not dim or lock
 * during a 45-minute match. Re-acquires automatically when returning from background.
 */
export class ScreenWakeLock {
  private sentinel: WakeLockSentinel | null = null;
  private active = false;

  private readonly onVisibilityChange = () => {
    if (this.active && document.visibilityState === "visible") {
      void this.requestNow();
    }
  };

  async acquire(): Promise<void> {
    this.active = true;
    document.addEventListener("visibilitychange", this.onVisibilityChange);
    await this.requestNow();
  }

  async release(): Promise<void> {
    this.active = false;
    document.removeEventListener("visibilitychange", this.onVisibilityChange);
    const current = this.sentinel;
    this.sentinel = null;
    if (current) {
      await current.release().catch(() => {});
    }
  }

  private async requestNow(): Promise<void> {
    if (!this.active) return;
    const wakeLock = navigator.wakeLock;
    if (!wakeLock || typeof wakeLock.request !== "function") return;
    try {
      this.sentinel = await wakeLock.request("screen");
    } catch {
      // Wake Lock can fail silently on low battery or unsupported browsers.
    }
  }
}
