const API_BASE = import.meta.env.VITE_API_URL ?? '/api/v1';

/** A non-ok HTTP response, with its status so callers can tell a 429 from a failure. */
export class HttpError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
  }
}

interface UploadResponse {
  job_id: string;
  status: string;
  message: string;
}

interface JobStatusResponse {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  progress: number;
  message: string;
  completed_at: string | null;
  download_url: string | null;
  processing_time: number | null;
}

export async function uploadAudio(
  file: File,
  signal?: AbortSignal,
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/denoise`, {
    method: 'POST',
    body: formData,
    signal,
  });

  if (!res.ok) throw await backendError(res, 'Upload');

  return res.json();
}

interface UploadGrant {
  upload_id: string;
  url: string;
  fields: Record<string, string>;
  expires_in: number;
  max_bytes: number;
}

const HTTP_TOO_MANY_REQUESTS = 429;

const BUSY_MESSAGE = 'The restorer is busy with another recording. Try again in a minute.';

interface Refusal {
  error: Error;
  /** True when the platform, not the app, refused the request because it is busy. */
  busy: boolean;
}

/**
 * Reads a refused request: the backend's reason, or a fallback naming the step.
 *
 * A 429 with no `detail` comes from the platform, not the app: with one execution
 * environment (the Lambda deployment in ADR 009) a request sent while another runs
 * is refused before the app sees it. The app's own rate limit sends a `detail`.
 */
async function readRefusal(res: Response, step: string): Promise<Refusal> {
  const err = await res.json().catch(() => ({ detail: `${step} failed` }));
  const detail: string | undefined = err.detail ?? undefined;
  const busy = res.status === HTTP_TOO_MANY_REQUESTS && detail === undefined;
  const fallback = busy ? BUSY_MESSAGE : `${step} failed (${res.status})`;
  return { error: new Error(detail ?? fallback), busy };
}

async function backendError(res: Response, step: string): Promise<Error> {
  return (await readRefusal(res, step)).error;
}

// A start refused because the restorer is busy is sent again: the upload stays in
// storage, and the backend accepts a start for 900 s after it (UPLOAD_START_SECONDS).
// These are separate from the status polling's constants so that each can be tuned alone.
const FIRST_START_RETRY_DELAY_MS = 1500;
const MAX_START_RETRY_DELAY_MS = 10_000;
const START_RETRY_LIMIT_MS = 120_000;

/** Resolves after `ms`, or rejects with AbortError as soon as `signal` aborts. */
function waitUnlessAborted(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const aborted = (): DOMException => new DOMException('Upload aborted', 'AbortError');
    if (signal?.aborted) {
      reject(aborted());
      return;
    }
    // Runs only after the listener is added below, when timeoutId is already set
    const onAbort = (): void => {
      clearTimeout(timeoutId);
      reject(aborted());
    };
    const timeoutId = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/** Starts the job for an uploaded file, sending the start again while the restorer is busy. */
async function startUpload(uploadId: string, signal?: AbortSignal): Promise<UploadResponse> {
  const startedAt = Date.now();
  let delayMs = FIRST_START_RETRY_DELAY_MS;
  for (;;) {
    const res = await fetch(`${API_BASE}/uploads/${uploadId}/denoise`, { method: 'POST', signal });
    if (res.ok) return res.json();
    const refusal = await readRefusal(res, 'Upload');
    if (!refusal.busy || Date.now() - startedAt >= START_RETRY_LIMIT_MS) throw refusal.error;
    await waitUnlessAborted(delayMs, signal);
    delayMs = Math.min(delayMs * 2, MAX_START_RETRY_DELAY_MS);
  }
}

/** Posts the file to storage with the grant's fields; S3 requires the file last. */
async function postToStorage(grant: UploadGrant, file: File, signal?: AbortSignal): Promise<void> {
  const form = new FormData();
  for (const [name, value] of Object.entries(grant.fields)) {
    form.append(name, value);
  }
  form.append('file', file);

  const res = await fetch(grant.url, { method: 'POST', body: form, signal });
  if (res.ok) return;
  // S3 answers with an XML error document; only its code is read
  const body = await res.text().catch(() => '');
  if (body.includes('<Code>EntityTooLarge</Code>')) {
    const maxMb = Math.round(grant.max_bytes / (1024 * 1024));
    throw new Error(`File too large (max ${maxMb} MB)`);
  }
  throw new Error('Upload to storage failed');
}

/**
 * Uploads through a storage grant (docs/adr/011-upload-grants.md): asks the
 * backend for a grant, posts the file straight to storage, then asks the backend
 * to start the job. Resolves to the same response as uploadAudio.
 */
export async function uploadAudioViaGrant(
  file: File,
  signal?: AbortSignal,
): Promise<UploadResponse> {
  const grantRes = await fetch(`${API_BASE}/uploads`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename: file.name }),
    signal,
  });
  if (!grantRes.ok) throw await backendError(grantRes, 'Upload');
  const grant: UploadGrant = await grantRes.json();

  await postToStorage(grant, file, signal);
  return startUpload(grant.upload_id, signal);
}

export async function getJobStatus(
  jobId: string,
  signal?: AbortSignal,
): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE}/status/${jobId}`, { signal });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Status check failed' }));
    throw new HttpError(err.detail ?? `Status check failed (${res.status})`, res.status);
  }

  return res.json();
}

export function getDownloadUrl(jobId: string, format: string = 'wav'): string {
  return `${API_BASE}/download/${jobId}?format=${format}`;
}

const MAX_POLL_DURATION = 300_000;

// A throttled status check waits this long at most before the next try.
const MAX_THROTTLED_DELAY_MS = 10_000;

const KNOWN_STATUSES = new Set(['queued', 'processing', 'completed', 'failed']);

export async function pollUntilDone(
  jobId: string,
  onUpdate: (status: JobStatusResponse) => void,
  signal?: AbortSignal,
  intervalMs = 1500,
): Promise<JobStatusResponse> {
  return new Promise((resolve, reject) => {
    let timeoutId: ReturnType<typeof setTimeout> | undefined;
    const startTime = Date.now();
    let throttledDelayMs = intervalMs;

    const cleanup = (): void => {
      if (timeoutId !== undefined) clearTimeout(timeoutId);
      if (signal) signal.removeEventListener('abort', onAbort);
    };

    const onAbort = (): void => {
      cleanup();
      reject(new DOMException('Polling aborted', 'AbortError'));
    };

    if (signal?.aborted) {
      reject(new DOMException('Polling aborted', 'AbortError'));
      return;
    }

    signal?.addEventListener('abort', onAbort);

    const poll = async (): Promise<void> => {
      if (signal?.aborted) return;

      if (Date.now() - startTime > MAX_POLL_DURATION) {
        cleanup();
        reject(new Error('Processing timed out'));
        return;
      }

      try {
        const status = await getJobStatus(jobId, signal);
        throttledDelayMs = intervalMs;
        try {
          onUpdate(status);
        } catch (callbackErr) {
          cleanup();
          reject(callbackErr);
          return;
        }

        if (status.status === 'completed') {
          cleanup();
          resolve(status);
        } else if (status.status === 'failed') {
          cleanup();
          reject(new Error(status.message || 'Processing failed'));
        } else if (!KNOWN_STATUSES.has(status.status)) {
          cleanup();
          reject(new Error(`Unexpected job status: ${status.status}`));
        } else {
          timeoutId = setTimeout(poll, intervalMs);
        }
      } catch (err) {
        // A backend with one execution environment (the Lambda deployment in ADR 009)
        // answers 429 while another request holds it, so a throttled check says
        // nothing about this job. Back off and ask again.
        if (err instanceof HttpError && err.status === HTTP_TOO_MANY_REQUESTS) {
          timeoutId = setTimeout(poll, throttledDelayMs);
          throttledDelayMs = Math.min(throttledDelayMs * 2, MAX_THROTTLED_DELAY_MS);
          return;
        }
        cleanup();
        if (err instanceof DOMException && err.name === 'AbortError') {
          reject(err);
          return;
        }
        reject(err);
      }
    };

    poll();
  });
}
