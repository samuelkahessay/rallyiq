/// <reference lib="webworker" />
import type { RecordingSidecar } from "./types";

const ctx = self as DedicatedWorkerGlobalScope;
const RECORDINGS_DIR = "rallyiq-recordings";

interface DirHandleIterable extends FileSystemDirectoryHandle {
  entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
}

type OpfsRequest =
  | { readonly reqId: number; readonly action: "probe" }
  | {
      readonly reqId: number;
      readonly action: "open";
      readonly id: string;
      readonly videoFilename: string;
      readonly initialSidecar: RecordingSidecar;
    }
  | {
      readonly reqId: number;
      readonly action: "append";
      readonly id: string;
      readonly chunk: ArrayBuffer;
    }
  | {
      readonly reqId: number;
      readonly action: "finalize";
      readonly id: string;
      readonly sidecar: RecordingSidecar;
    }
  | { readonly reqId: number; readonly action: "list" }
  | {
      readonly reqId: number;
      readonly action: "delete";
      readonly id: string;
      readonly videoFilename: string;
    };

interface OpenStream {
  readonly videoFilename: string;
  readonly handle: FileSystemSyncAccessHandle;
  offset: number;
}

const openStreams = new Map<string, OpenStream>();
const encoder = new TextEncoder();
const decoder = new TextDecoder();

async function getRecordingsDir(): Promise<DirHandleIterable> {
  const root = await navigator.storage.getDirectory();
  return (await root.getDirectoryHandle(RECORDINGS_DIR, {
    create: true,
  })) as DirHandleIterable;
}

function writeAll(handle: FileSystemSyncAccessHandle, data: Uint8Array, startOffset: number): number {
  let written = 0;
  while (written < data.byteLength) {
    const slice = data.subarray(written);
    const n = handle.write(slice, { at: startOffset + written });
    if (n <= 0) throw new Error("OPFS sync write returned 0 bytes");
    written += n;
  }
  return startOffset + written;
}

async function writeSidecarJson(
  dir: FileSystemDirectoryHandle,
  id: string,
  sidecar: RecordingSidecar
): Promise<void> {
  const handle = await dir.getFileHandle(`${id}.json`, {
    create: true,
  });
  if (typeof handle.createSyncAccessHandle !== "function") {
    throw new Error("createSyncAccessHandle is not available");
  }
  const sync = await handle.createSyncAccessHandle();
  try {
    const bytes = encoder.encode(JSON.stringify(sidecar, null, 2));
    sync.truncate(0);
    writeAll(sync, bytes, 0);
    sync.flush();
  } finally {
    sync.close();
  }
}

async function readSidecarJson(
  fileHandle: FileSystemFileHandle
): Promise<RecordingSidecar | null> {
  try {
    const file = await fileHandle.getFile();
    const buf = await file.arrayBuffer();
    return JSON.parse(decoder.decode(buf)) as RecordingSidecar;
  } catch {
    return null;
  }
}

async function handleProbe(): Promise<{ supported: boolean; reason: string | null }> {
  if (!navigator.storage || typeof navigator.storage.getDirectory !== "function") {
    return { supported: false, reason: "OPFS is not supported by this browser." };
  }
  try {
    const dir = await getRecordingsDir();
    const probeHandle = await dir.getFileHandle(".opfs-probe", {
      create: true,
    });
    if (typeof probeHandle.createSyncAccessHandle !== "function") {
      await dir.removeEntry(".opfs-probe").catch(() => {});
      return {
        supported: false,
        reason: "OPFS SyncAccessHandle is not supported by this browser.",
      };
    }
    const sync = await probeHandle.createSyncAccessHandle();
    try {
      sync.truncate(0);
      writeAll(sync, new Uint8Array([1]), 0);
      sync.flush();
    } finally {
      sync.close();
    }
    await dir.removeEntry(".opfs-probe").catch(() => {});
    return { supported: true, reason: null };
  } catch (error) {
    return {
      supported: false,
      reason: error instanceof Error ? error.message : String(error),
    };
  }
}

async function handleOpen(
  id: string,
  videoFilename: string,
  initialSidecar: RecordingSidecar
): Promise<void> {
  const existing = openStreams.get(id);
  if (existing) {
    try {
      existing.handle.close();
    } catch {
      // ignore
    }
    openStreams.delete(id);
  }

  const dir = await getRecordingsDir();
  const fileHandle = await dir.getFileHandle(videoFilename, {
    create: true,
  });
  if (typeof fileHandle.createSyncAccessHandle !== "function") {
    throw new Error("createSyncAccessHandle is not available");
  }
  const sync = await fileHandle.createSyncAccessHandle();
  sync.truncate(0);
  sync.flush();
  openStreams.set(id, { videoFilename, handle: sync, offset: 0 });
  await writeSidecarJson(dir, id, initialSidecar);
}

function handleAppend(id: string, chunk: ArrayBuffer): number {
  const stream = openStreams.get(id);
  if (!stream) throw new Error(`No open OPFS stream for ${id}`);
  const bytes = new Uint8Array(chunk);
  if (bytes.byteLength === 0) return stream.offset;
  stream.offset = writeAll(stream.handle, bytes, stream.offset);
  stream.handle.flush();
  return stream.offset;
}

async function handleFinalize(
  id: string,
  sidecar: RecordingSidecar
): Promise<number> {
  const stream = openStreams.get(id);
  let totalBytes = sidecar.videoBytes;
  if (stream) {
    try {
      stream.handle.flush();
      totalBytes = stream.handle.getSize();
    } finally {
      stream.handle.close();
      openStreams.delete(id);
    }
  }
  const dir = await getRecordingsDir();
  const updated: RecordingSidecar = {
    ...sidecar,
    videoBytes: totalBytes,
  };
  await writeSidecarJson(dir, id, updated);
  return totalBytes;
}

async function handleList(): Promise<RecordingSidecar[]> {
  const dir = await getRecordingsDir();
  const sidecars = new Map<string, RecordingSidecar>();
  const videoFiles = new Map<string, { filename: string; size: number }>();

  for await (const [name, handle] of dir.entries()) {
    if (handle.kind !== "file" || name.startsWith(".")) continue;
    const fileHandle = handle as FileSystemFileHandle;
    if (name.endsWith(".json")) {
      const parsed = await readSidecarJson(fileHandle);
      if (parsed && parsed.id) {
        sidecars.set(parsed.id, parsed);
      }
    } else if (name.endsWith(".mp4") || name.endsWith(".webm")) {
      const id = name.replace(/\.(mp4|webm)$/i, "");
      try {
        const file = await fileHandle.getFile();
        videoFiles.set(id, { filename: name, size: file.size });
      } catch {
        // File might currently be open by an active recording; skip size query.
        videoFiles.set(id, { filename: name, size: 0 });
      }
    }
  }

  const results: RecordingSidecar[] = [];
  for (const [id, video] of videoFiles.entries()) {
    if (openStreams.has(id)) continue;
    if (video.size === 0) continue;
    const meta = sidecars.get(id);
    if (meta) {
      results.push({
        ...meta,
        videoFilename: video.filename,
        videoBytes: video.size,
      });
    } else {
      const mimeType = video.filename.endsWith(".mp4") ? "video/mp4" : "video/webm";
      results.push({
        version: 1,
        id,
        videoFilename: video.filename,
        mimeType,
        videoBytes: video.size,
        startedAt: new Date().toISOString(),
        stoppedAt: new Date().toISOString(),
        durationSeconds: 0,
        frameSize: { width: 0, height: 0 },
        modelVersion: null,
        completed: false,
        courtLock: null,
      });
    }
  }

  results.sort((a, b) => b.startedAt.localeCompare(a.startedAt));
  return results;
}

async function handleDelete(id: string, videoFilename: string): Promise<void> {
  const open = openStreams.get(id);
  if (open) {
    try {
      open.handle.close();
    } catch {
      // ignore
    }
    openStreams.delete(id);
  }
  const dir = await getRecordingsDir();
  await dir.removeEntry(videoFilename).catch(() => {});
  await dir.removeEntry(`${id}.json`).catch(() => {});
}

ctx.onmessage = async (event: MessageEvent<OpfsRequest>) => {
  const req = event.data;
  try {
    let result: unknown;
    switch (req.action) {
      case "probe":
        result = await handleProbe();
        break;
      case "open":
        await handleOpen(req.id, req.videoFilename, req.initialSidecar);
        result = true;
        break;
      case "append":
        result = handleAppend(req.id, req.chunk);
        break;
      case "finalize":
        result = await handleFinalize(req.id, req.sidecar);
        break;
      case "list":
        result = await handleList();
        break;
      case "delete":
        await handleDelete(req.id, req.videoFilename);
        result = true;
        break;
    }
    ctx.postMessage({ reqId: req.reqId, ok: true, result });
  } catch (error) {
    ctx.postMessage({
      reqId: req.reqId,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    });
  }
};
