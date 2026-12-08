import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  formatCameraError,
  openCourtCamera,
  type RearLensPair,
  stopMediaStream,
  switchCameraLens,
} from "./camera/cameraManager";
import { checkEnvironment } from "./camera/environment";
import { ScreenWakeLock } from "./camera/wakeLock";
import type { Size } from "./court";
import { MatchRecorder } from "./recording/mediaRecorder";
import { RecordingStore } from "./recording/recordingStore";
import { saveSidecarJson, saveVideoFile } from "./recording/saveRecording";
import { buildCourtLockSidecar } from "./recording/sidecar";
import type { StoredRecordingSummary } from "./recording/types";
import { CaptureScreen, type CaptureStage } from "./ui/CaptureScreen";
import { StartScreen } from "./ui/StartScreen";
import {
  type CourtFeedUpdate,
  CourtWorkerClient,
  type CourtWorkerStatus,
  type InferenceStats,
} from "./worker/courtWorkerClient";

const INITIAL_WORKER_STATUS: CourtWorkerStatus = {
  ready: false,
  modelAvailable: false,
  modelVersion: null,
  inputSize: null,
  error: null,
};

const INITIAL_STATS: InferenceStats = {
  sampleCount: 0,
  lastMs: null,
  avgMs: null,
  minMs: null,
  maxMs: null,
};

export function App() {
  const envIssues = useMemo(() => checkEnvironment(), []);

  const storeRef = useRef<RecordingStore | null>(null);
  const wakeLockRef = useRef<ScreenWakeLock | null>(null);
  const workerRef = useRef<CourtWorkerClient | null>(null);
  const recorderRef = useRef<MatchRecorder | null>(null);
  const videoSizeRef = useRef<Size>({ width: 0, height: 0 });
  const feedRef = useRef<CourtFeedUpdate | null>(null);

  const [storageMode, setStorageMode] = useState<"opfs" | "memory">("opfs");
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const [recordings, setRecordings] = useState<StoredRecordingSummary[]>([]);
  const [busyRecordingId, setBusyRecordingId] = useState<string | null>(null);

  const [stream, setStream] = useState<MediaStream | null>(null);
  const [openingCamera, setOpeningCamera] = useState(false);
  const [cameraError, setCameraError] = useState<{
    title: string;
    detail: string;
  } | null>(null);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [audioWarning, setAudioWarning] = useState<string | null>(null);
  const [lenses, setLenses] = useState<RearLensPair | null>(null);
  const [activeLens, setActiveLens] = useState<"ultrawide" | "wide">("wide");
  const [switchingLens, setSwitchingLens] = useState(false);

  const [workerStatus, setWorkerStatus] = useState<CourtWorkerStatus>(
    INITIAL_WORKER_STATUS
  );
  const [feedOutput, setFeedOutput] = useState<CourtFeedUpdate | null>(null);
  const [inferenceStats, setInferenceStats] =
    useState<InferenceStats>(INITIAL_STATS);

  const [stage, setStage] = useState<CaptureStage>("setup");
  const [recordingElapsedSec, setRecordingElapsedSec] = useState(0);
  const [recordingError, setRecordingError] = useState<string | null>(null);
  const [finishedRecording, setFinishedRecording] =
    useState<StoredRecordingSummary | null>(null);
  const [savingBusy, setSavingBusy] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  const refreshRecordings = useCallback(async () => {
    const store = storeRef.current;
    if (!store) return;
    try {
      const list = await store.listRecordings();
      setRecordings(list);
    } catch {
      // Ignore listing failure during shutdown.
    }
  }, []);

  const refreshStorageWarning = useCallback(async () => {
    const store = storeRef.current;
    if (!store) return;
    const quota = await store.checkStorageQuota();
    if (quota.isLowSpace && quota.availableBytes !== null) {
      const mb = Math.round(quota.availableBytes / (1024 * 1024));
      setStorageWarning(
        `About ${mb} MB free in browser storage. Long matches need more space; delete old recordings or free storage before recording.`
      );
    } else {
      setStorageWarning(null);
    }
  }, []);

  // Initialize OPFS store once on mount.
  useEffect(() => {
    const store = new RecordingStore();
    storeRef.current = store;
    wakeLockRef.current = new ScreenWakeLock();

    void (async () => {
      const mode = await store.init();
      setStorageMode(mode);
      await refreshRecordings();
      await refreshStorageWarning();
    })();

    return () => {
      void wakeLockRef.current?.release();
      workerRef.current?.dispose();
      workerRef.current = null;
      store.dispose();
    };
  }, [refreshRecordings, refreshStorageWarning]);

  // 1 Hz elapsed clock while recording.
  useEffect(() => {
    if (stage !== "recording") return;
    const id = window.setInterval(() => {
      if (recorderRef.current) {
        setRecordingElapsedSec(recorderRef.current.elapsedSeconds);
      }
    }, 500);
    return () => window.clearInterval(id);
  }, [stage]);

  const ensureWorker = useCallback(() => {
    if (workerRef.current) return workerRef.current;
    const client = new CourtWorkerClient({
      onReady: (status) => {
        setWorkerStatus(status);
      },
      onResult: (update, stats) => {
        feedRef.current = update;
        setFeedOutput(update);
        setInferenceStats(stats);
      },
    });
    workerRef.current = client;
    return client;
  }, []);

  useEffect(() => {
    ensureWorker();
  }, [ensureWorker]);

  const handleOpenCamera = useCallback(async () => {
    setCameraError(null);
    setRecordingError(null);
    setSaveMessage(null);
    setOpeningCamera(true);
    try {
      const result = await openCourtCamera();
      setStream(result.stream);
      setAudioEnabled(result.audioEnabled);
      setAudioWarning(result.audioWarning);
      setLenses(result.lenses);
      setActiveLens(result.activeLens);
      setStage("setup");
      setFinishedRecording(null);
      setFeedOutput(null);
      feedRef.current = null;

      const worker = ensureWorker();
      worker.reset();
      await wakeLockRef.current?.acquire();
      await refreshStorageWarning();
    } catch (error) {
      setCameraError(formatCameraError(error));
    } finally {
      setOpeningCamera(false);
    }
  }, [ensureWorker, refreshStorageWarning]);

  const handleCloseCamera = useCallback(async () => {
    if (recorderRef.current) {
      try {
        await recorderRef.current.stop();
      } catch {
        // ignore
      }
      recorderRef.current = null;
    }
    stopMediaStream(stream);
    setStream(null);
    setStage("setup");
    setFinishedRecording(null);
    setRecordingError(null);
    setSaveMessage(null);
    setFeedOutput(null);
    feedRef.current = null;
    workerRef.current?.reset();
    await wakeLockRef.current?.release();
    await refreshRecordings();
    await refreshStorageWarning();
  }, [stream, refreshRecordings, refreshStorageWarning]);

  const handleSwitchLens = useCallback(
    async (lens: "ultrawide" | "wide") => {
      if (!lenses || lens === activeLens || stage !== "setup") return;
      setSwitchingLens(true);
      setRecordingError(null);
      try {
        const deviceId = lens === "ultrawide" ? lenses.ultraWideId : lenses.wideId;
        const switched = await switchCameraLens(stream, deviceId, audioEnabled);
        setStream(switched.stream);
        setAudioEnabled(switched.audioEnabled);
        setAudioWarning(switched.audioWarning);
        setActiveLens(lens);
        setFeedOutput(null);
        feedRef.current = null;
        workerRef.current?.reset();
      } catch (error) {
        const formatted = formatCameraError(error);
        setRecordingError(`${formatted.title}: ${formatted.detail}`);
      } finally {
        setSwitchingLens(false);
      }
    },
    [lenses, activeLens, stage, stream, audioEnabled]
  );

  const handleStartRecording = useCallback(async () => {
    if (!stream || !storeRef.current || stage !== "setup") return;
    setRecordingError(null);
    setSaveMessage(null);
    await refreshStorageWarning();

    try {
      const recorder = await MatchRecorder.start({
        stream,
        store: storeRef.current,
        frameSize: videoSizeRef.current,
        modelVersion: workerStatus.modelVersion,
        getCourtLock: () => {
          const cur = feedRef.current;
          return buildCourtLockSidecar(
            cur?.fit ?? null,
            cur?.isRecheckingHeldFit ?? false,
            cur?.lineRefinement ?? null
          );
        },
        onError: (msg) => {
          setRecordingError(msg);
        },
        onAutoFinalized: (summary, reason) => {
          recorderRef.current = null;
          setFinishedRecording(summary);
          setStage("ready");
          setSaveMessage(reason);
          void refreshRecordings();
        },
      });
      recorderRef.current = recorder;
      setRecordingElapsedSec(0);
      setStage("recording");
    } catch (error) {
      setRecordingError(
        `Could not start recording: ${error instanceof Error ? error.message : String(error)}`
      );
    }
  }, [stream, stage, workerStatus.modelVersion, refreshRecordings, refreshStorageWarning]);

  const handleStopRecording = useCallback(async () => {
    const recorder = recorderRef.current;
    if (!recorder) return;
    recorderRef.current = null;
    try {
      const summary = await recorder.stop();
      setFinishedRecording(summary);
      setStage("ready");
      await refreshRecordings();
      await refreshStorageWarning();
    } catch (error) {
      setRecordingError(
        `Could not finalize recording: ${error instanceof Error ? error.message : String(error)}`
      );
      setStage("setup");
    }
  }, [refreshRecordings, refreshStorageWarning]);

  const handleSaveStoredVideo = useCallback(async (summary: StoredRecordingSummary) => {
    const store = storeRef.current;
    if (!store) return;
    setBusyRecordingId(summary.id);
    setSavingBusy(true);
    setSaveMessage(null);
    try {
      const file = await store.readVideoFile(summary);
      const outcome = await saveVideoFile(file);
      if (outcome === "downloaded") {
        setSaveMessage(`Downloaded ${file.name}.`);
      } else if (outcome === "shared") {
        setSaveMessage("Shared video.");
      }
    } catch (error) {
      setSaveMessage(
        `Could not save video: ${error instanceof Error ? error.message : String(error)}`
      );
    } finally {
      setBusyRecordingId(null);
      setSavingBusy(false);
    }
  }, []);

  const handleSaveStoredSidecar = useCallback(
    async (summary: StoredRecordingSummary) => {
      setBusyRecordingId(summary.id);
      setSavingBusy(true);
      setSaveMessage(null);
      try {
        const outcome = await saveSidecarJson(summary.sidecar);
        if (outcome === "downloaded") {
          setSaveMessage(`Downloaded ${summary.sidecarFilename}.`);
        } else if (outcome === "shared") {
          setSaveMessage("Shared Court Lock data.");
        }
      } catch (error) {
        setSaveMessage(
          `Could not save Court Lock data: ${error instanceof Error ? error.message : String(error)}`
        );
      } finally {
        setBusyRecordingId(null);
        setSavingBusy(false);
      }
    },
    []
  );

  const handleDeleteStored = useCallback(
    async (summary: StoredRecordingSummary) => {
      const store = storeRef.current;
      if (!store) return;
      if (!window.confirm("Delete this Recording from this phone? This cannot be undone.")) {
        return;
      }
      setBusyRecordingId(summary.id);
      try {
        await store.deleteRecording(summary);
        await refreshRecordings();
        await refreshStorageWarning();
      } finally {
        setBusyRecordingId(null);
      }
    },
    [refreshRecordings, refreshStorageWarning]
  );

  const handleRetake = useCallback(async () => {
    const current = finishedRecording;
    if (
      current &&
      !window.confirm("Delete this Recording and start again? This cannot be undone.")
    ) {
      return;
    }
    setFinishedRecording(null);
    setSaveMessage(null);
    setRecordingError(null);
    setStage("setup");
    if (current && storeRef.current) {
      await storeRef.current.deleteRecording(current).catch(() => {});
      await refreshRecordings();
      await refreshStorageWarning();
    }
  }, [finishedRecording, refreshRecordings, refreshStorageWarning]);

  const handleVideoSizeChange = useCallback((size: Size) => {
    const previous = videoSizeRef.current;
    videoSizeRef.current = size;
    // The phone was rotated: landmarks gathered in the old frame do not belong to the new one.
    if (
      previous.width > 0 &&
      (previous.width !== size.width || previous.height !== size.height)
    ) {
      workerRef.current?.reset();
      feedRef.current = null;
      setFeedOutput(null);
    }
  }, []);

  if (!stream) {
    return (
      <StartScreen
        envIssues={envIssues}
        cameraError={cameraError}
        openingCamera={openingCamera}
        storageMode={storageMode}
        storageWarning={storageWarning}
        recordings={recordings}
        busyRecordingId={busyRecordingId}
        onOpenCamera={() => void handleOpenCamera()}
        onSaveVideo={(rec) => void handleSaveStoredVideo(rec)}
        onSaveSidecar={(rec) => void handleSaveStoredSidecar(rec)}
        onDeleteRecording={(rec) => void handleDeleteStored(rec)}
      />
    );
  }

  return (
    <CaptureScreen
      stream={stream}
      stage={stage}
      workerClient={workerRef.current}
      workerStatus={workerStatus}
      feedOutput={feedOutput}
      inferenceStats={inferenceStats}
      lenses={lenses}
      activeLens={activeLens}
      switchingLens={switchingLens}
      audioWarning={audioWarning}
      storageMode={storageMode}
      storageWarning={storageWarning}
      recordingError={recordingError}
      recordingElapsedSec={recordingElapsedSec}
      finishedRecording={finishedRecording}
      savingBusy={savingBusy}
      saveMessage={saveMessage}
      onVideoSizeChange={handleVideoSizeChange}
      onSwitchLens={(lens) => void handleSwitchLens(lens)}
      onStartRecording={() => void handleStartRecording()}
      onStopRecording={() => void handleStopRecording()}
      onSaveVideo={() => {
        if (finishedRecording) void handleSaveStoredVideo(finishedRecording);
      }}
      onSaveSidecar={() => {
        if (finishedRecording) void handleSaveStoredSidecar(finishedRecording);
      }}
      onRetake={() => void handleRetake()}
      onBack={() => void handleCloseCamera()}
    />
  );
}
