import { sidecarFilenameFor } from "./sidecar";
import type {
  RecordingSidecar,
  StorageQuotaInfo,
  StoredRecordingSummary,
} from "./types";

const RECORDINGS_DIR = "rallyiq-recordings";
const LOW_SPACE_THRESHOLD_BYTES = 500 * 1024 * 1024; // 500 MB

interface OpfsWorkerResponse {
  readonly reqId: number;
  readonly ok: boolean;
  readonly result?: unknown;
  readonly error?: string;
}

interface MemoryEntry {
  readonly chunks: Uint8Array[];
  sidecar: RecordingSidecar;
}

/**
 * Manages persisted recordings in OPFS (via a dedicated SyncAccessHandle worker for iOS Safari
 * compatibility), with automatic fallback to in-memory chunks if OPFS is unavailable.
 */
export class RecordingStore {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private pending = new Map<
    number,
    { resolve: (value: unknown) => void; reject: (reason: Error) => void }
  >();
  private memoryEntries = new Map<string, MemoryEntry>();

  storageMode: "opfs" | "memory" = "memory";
  fallbackReason: string | null = null;

  async init(): Promise<"opfs" | "memory"> {
    try {
      this.worker = new Worker(new URL("./opfsWorker.ts", import.meta.url), {
        type: "module",
      });
      this.worker.onmessage = (event: MessageEvent<OpfsWorkerResponse>) => {
        const msg = event.data;
        const entry = this.pending.get(msg.reqId);
        if (!entry) return;
        this.pending.delete(msg.reqId);
        if (msg.ok) entry.resolve(msg.result);
        else entry.reject(new Error(msg.error ?? "OPFS worker error"));
      };
      this.worker.onerror = (event) => {
        for (const entry of this.pending.values()) {
          entry.reject(new Error(event.message || "OPFS worker crashed"));
        }
        this.pending.clear();
      };

      const probe = (await this.callWorker({ action: "probe" })) as {
        supported: boolean;
        reason: string | null;
      };
      if (probe.supported) {
        this.storageMode = "opfs";
        this.fallbackReason = null;
        return "opfs";
      }
      this.fallbackReason = probe.reason;
    } catch (error) {
      this.fallbackReason =
        error instanceof Error ? error.message : String(error);
    }

    this.worker?.terminate();
    this.worker = null;
    this.storageMode = "memory";
    return "memory";
  }

  async openRecording(
    id: string,
    videoFilename: string,
    initialSidecar: RecordingSidecar
  ): Promise<void> {
    if (this.storageMode === "opfs" && this.worker) {
      await this.callWorker({
        action: "open",
        id,
        videoFilename,
        initialSidecar,
      });
      return;
    }
    this.memoryEntries.set(id, { chunks: [], sidecar: initialSidecar });
  }

  async appendChunk(id: string, chunk: ArrayBuffer): Promise<number> {
    if (this.storageMode === "opfs" && this.worker) {
      return (await this.callWorker(
        { action: "append", id, chunk },
        [chunk]
      )) as number;
    }
    const entry = this.memoryEntries.get(id);
    if (!entry) throw new Error(`No in-memory recording ${id}`);
    entry.chunks.push(new Uint8Array(chunk));
    return entry.chunks.reduce((sum, c) => sum + c.byteLength, 0);
  }

  async finalizeRecording(
    id: string,
    sidecar: RecordingSidecar
  ): Promise<StoredRecordingSummary> {
    let totalBytes = sidecar.videoBytes;
    if (this.storageMode === "opfs" && this.worker) {
      totalBytes = (await this.callWorker({
        action: "finalize",
        id,
        sidecar,
      })) as number;
    } else {
      const entry = this.memoryEntries.get(id);
      if (entry) {
        totalBytes = entry.chunks.reduce((sum, c) => sum + c.byteLength, 0);
        entry.sidecar = { ...sidecar, videoBytes: totalBytes };
      }
    }
    return this.toSummary({ ...sidecar, videoBytes: totalBytes });
  }

  async listRecordings(): Promise<StoredRecordingSummary[]> {
    if (this.storageMode === "opfs" && this.worker) {
      const list = (await this.callWorker({ action: "list" })) as RecordingSidecar[];
      return list.map((s) => this.toSummary(s));
    }
    const out: StoredRecordingSummary[] = [];
    for (const entry of this.memoryEntries.values()) {
      const bytes = entry.chunks.reduce((sum, c) => sum + c.byteLength, 0);
      if (bytes > 0) {
        out.push(this.toSummary({ ...entry.sidecar, videoBytes: bytes }));
      }
    }
    out.sort((a, b) => b.startedAt.localeCompare(a.startedAt));
    return out;
  }

  async readVideoFile(summary: StoredRecordingSummary): Promise<File> {
    if (summary.storage === "opfs") {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(RECORDINGS_DIR);
      const handle = await dir.getFileHandle(summary.videoFilename);
      const file = await handle.getFile();
      // Ensure the File carries the recorded MIME type so iOS Web Share offers "Save Video".
      return new File([file], summary.videoFilename, {
        type: summary.mimeType || file.type || "video/mp4",
        lastModified: file.lastModified,
      });
    }
    const entry = this.memoryEntries.get(summary.id);
    if (!entry) throw new Error("Recording is no longer in memory.");
    const blobParts: BlobPart[] = entry.chunks.map(
      (c) => c.buffer.slice(c.byteOffset, c.byteOffset + c.byteLength) as ArrayBuffer
    );
    return new File(blobParts, summary.videoFilename, {
      type: summary.mimeType || "video/webm",
    });
  }

  async deleteRecording(summary: StoredRecordingSummary): Promise<void> {
    if (summary.storage === "opfs" && this.worker) {
      await this.callWorker({
        action: "delete",
        id: summary.id,
        videoFilename: summary.videoFilename,
      });
      return;
    }
    this.memoryEntries.delete(summary.id);
  }

  async checkStorageQuota(): Promise<StorageQuotaInfo> {
    if (!navigator.storage || typeof navigator.storage.estimate !== "function") {
      return {
        quotaBytes: null,
        usageBytes: null,
        availableBytes: null,
        isLowSpace: false,
      };
    }
    try {
      const est = await navigator.storage.estimate();
      const quotaBytes = typeof est.quota === "number" ? est.quota : null;
      const usageBytes = typeof est.usage === "number" ? est.usage : null;
      const availableBytes =
        quotaBytes !== null && usageBytes !== null
          ? Math.max(0, quotaBytes - usageBytes)
          : null;
      const isLowSpace =
        availableBytes !== null && availableBytes < LOW_SPACE_THRESHOLD_BYTES;
      return { quotaBytes, usageBytes, availableBytes, isLowSpace };
    } catch {
      return {
        quotaBytes: null,
        usageBytes: null,
        availableBytes: null,
        isLowSpace: false,
      };
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.pending.clear();
  }

  private toSummary(sidecar: RecordingSidecar): StoredRecordingSummary {
    return {
      id: sidecar.id,
      videoFilename: sidecar.videoFilename,
      sidecarFilename: sidecarFilenameFor(sidecar.videoFilename),
      mimeType: sidecar.mimeType,
      videoBytes: sidecar.videoBytes,
      startedAt: sidecar.startedAt,
      durationSeconds: sidecar.durationSeconds,
      completed: sidecar.completed,
      hasCourtLock: sidecar.courtLock !== null,
      storage: this.storageMode,
      sidecar,
    };
  }

  private callWorker(
    payload: Record<string, unknown>,
    transfer: Transferable[] = []
  ): Promise<unknown> {
    if (!this.worker) {
      return Promise.reject(new Error("OPFS worker is not initialized"));
    }
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject });
      this.worker!.postMessage({ ...payload, reqId }, transfer);
    });
  }
}
