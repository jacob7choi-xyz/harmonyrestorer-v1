import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import {
  uploadAudio,
  uploadAudioViaGrant,
  getJobStatus,
  getDownloadUrl,
  pollUntilDone,
  HttpError,
} from '../client'

vi.stubEnv('VITE_API_URL', '/api/v1')

const LAMBDA_THROTTLE_BODY = {
  Reason: 'ReservedFunctionConcurrentInvocationLimitExceeded',
  Type: 'User',
  message: 'Rate Exceeded.',
}
const BUSY_MESSAGE = 'The restorer is busy with another recording. Try again in a minute.'

function mockFetchResponse(data: unknown, ok = true, status = 200): void {
  globalThis.fetch = vi.fn().mockResolvedValueOnce({
    ok,
    status,
    json: () => Promise.resolve(data),
  })
}

describe('uploadAudio', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('sends file as FormData and returns response', async () => {
    const mockResponse = { job_id: 'abc-123', status: 'queued', message: 'Uploaded' }
    mockFetchResponse(mockResponse)

    const file = new File(['audio data'], 'test.wav', { type: 'audio/wav' })
    const result = await uploadAudio(file)

    expect(result).toEqual(mockResponse)
    expect(globalThis.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/denoise'),
      expect.objectContaining({ method: 'POST' }),
    )
  })

  it('throws on non-ok response', async () => {
    mockFetchResponse({ detail: 'File too large' }, false, 413)

    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await expect(uploadAudio(file)).rejects.toThrow('File too large')
  })

  it('throws generic message when error response has no detail', async () => {
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: false,
      status: 500,
      json: () => Promise.reject(new Error('parse error')),
    })

    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await expect(uploadAudio(file)).rejects.toThrow('Upload failed')
  })

  it('falls back to status code when detail field is missing', async () => {
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: false,
      status: 422,
      json: () => Promise.resolve({}),
    })

    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await expect(uploadAudio(file)).rejects.toThrow('Upload failed (422)')
  })

  it('says the restorer is busy when the platform throttles the request', async () => {
    // The body Lambda sends when reserved concurrency is in use (measured 2026-12-13)
    mockFetchResponse(LAMBDA_THROTTLE_BODY, false, 429)

    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await expect(uploadAudio(file)).rejects.toThrow(BUSY_MESSAGE)
  })

  it("keeps the backend's own reason for a 429 that has one", async () => {
    mockFetchResponse({ detail: 'Too many requests. Try again later.' }, false, 429)

    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await expect(uploadAudio(file)).rejects.toThrow('Too many requests. Try again later.')
  })

  it('passes AbortSignal to fetch', async () => {
    const mockResponse = { job_id: 'abc', status: 'queued', message: 'ok' }
    mockFetchResponse(mockResponse)

    const controller = new AbortController()
    const file = new File(['data'], 'test.wav', { type: 'audio/wav' })
    await uploadAudio(file, controller.signal)

    expect(globalThis.fetch).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ signal: controller.signal }),
    )
  })
})

describe('getJobStatus', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('fetches status for given job ID', async () => {
    const mockStatus = {
      job_id: 'abc-123',
      status: 'processing',
      progress: 50,
      message: 'Processing...',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }
    mockFetchResponse(mockStatus)

    const result = await getJobStatus('abc-123')
    expect(result).toEqual(mockStatus)
    expect(globalThis.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/status/abc-123'),
      expect.any(Object),
    )
  })

  it('throws on non-ok response', async () => {
    mockFetchResponse({ detail: 'Not found' }, false, 404)
    await expect(getJobStatus('bad-id')).rejects.toThrow('Not found')
  })

  it('falls back to status code when detail field is missing', async () => {
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: false,
      status: 502,
      json: () => Promise.resolve({}),
    })
    await expect(getJobStatus('abc')).rejects.toThrow('Status check failed (502)')
  })

  it('throws an HttpError that carries the response status', async () => {
    mockFetchResponse({ detail: 'Too many requests' }, false, 429)
    const error = await getJobStatus('abc').catch((e: unknown) => e)
    expect(error).toBeInstanceOf(HttpError)
    expect((error as HttpError).status).toBe(429)
    expect((error as HttpError).message).toBe('Too many requests')
  })

  it('passes AbortSignal to fetch', async () => {
    const mockStatus = {
      job_id: 'abc',
      status: 'processing',
      progress: 0,
      message: 'Working',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }
    mockFetchResponse(mockStatus)

    const controller = new AbortController()
    await getJobStatus('abc', controller.signal)

    expect(globalThis.fetch).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ signal: controller.signal }),
    )
  })
})

describe('getDownloadUrl', () => {
  it('returns correct download URL with default wav format', () => {
    const url = getDownloadUrl('abc-123')
    expect(url).toContain('/download/abc-123?format=wav')
  })

  it('includes the requested format', () => {
    const url = getDownloadUrl('abc-123', 'mp3')
    expect(url).toContain('/download/abc-123?format=mp3')
  })
})

describe('pollUntilDone', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('resolves when status is completed', async () => {
    const completedStatus = {
      job_id: 'abc',
      status: 'completed' as const,
      progress: 100,
      message: 'Done',
      completed_at: '2026-01-01',
      download_url: '/download/abc',
      processing_time: 5.0,
    }
    mockFetchResponse(completedStatus)

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)

    await vi.advanceTimersByTimeAsync(0)
    const result = await promise

    expect(result).toEqual(completedStatus)
    expect(onUpdate).toHaveBeenCalledWith(completedStatus)
  })

  it('rejects when status is failed', async () => {
    const failedStatus = {
      job_id: 'abc',
      status: 'failed' as const,
      progress: 0,
      message: 'Processing error',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }
    mockFetchResponse(failedStatus)

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)

    // Attach the catch handler before advancing timers to avoid unhandled rejection
    const rejection = promise.catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('Processing error')
  })

  it('polls multiple times before completing', async () => {
    const processingStatus = {
      job_id: 'abc',
      status: 'processing' as const,
      progress: 50,
      message: 'Working...',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }
    const completedStatus = {
      job_id: 'abc',
      status: 'completed' as const,
      progress: 100,
      message: 'Done',
      completed_at: '2026-01-01',
      download_url: '/download/abc',
      processing_time: 5.0,
    }

    // First call returns processing, second returns completed
    globalThis.fetch = vi.fn()
      .mockResolvedValueOnce({ ok: true, status: 200, json: () => Promise.resolve(processingStatus) })
      .mockResolvedValueOnce({ ok: true, status: 200, json: () => Promise.resolve(completedStatus) })

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)

    // First poll: processing
    await vi.advanceTimersByTimeAsync(0)
    expect(onUpdate).toHaveBeenCalledWith(processingStatus)

    // Second poll after interval
    await vi.advanceTimersByTimeAsync(1500)
    const result = await promise

    expect(result).toEqual(completedStatus)
    expect(onUpdate).toHaveBeenCalledTimes(2)
    expect(globalThis.fetch).toHaveBeenCalledTimes(2)
  })

  it('rejects on network error during polling', async () => {
    globalThis.fetch = vi.fn().mockRejectedValueOnce(new TypeError('Failed to fetch'))

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)
    const rejection = promise.catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(TypeError)
    expect(error.message).toBe('Failed to fetch')
  })

  it('rejects when aborted mid-poll', async () => {
    const controller = new AbortController()
    const abortError = new DOMException('The operation was aborted', 'AbortError')
    globalThis.fetch = vi.fn().mockRejectedValueOnce(abortError)

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate, controller.signal)
    const rejection = promise.catch((e: unknown) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(DOMException)
    expect((error as DOMException).name).toBe('AbortError')
  })

  it('rejects when aborted between polls', async () => {
    const processingStatus = {
      job_id: 'abc',
      status: 'processing' as const,
      progress: 50,
      message: 'Working...',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }

    // First poll succeeds with processing, second never happens (aborted)
    globalThis.fetch = vi.fn()
      .mockResolvedValueOnce({ ok: true, status: 200, json: () => Promise.resolve(processingStatus) })

    const controller = new AbortController()
    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate, controller.signal)
    const rejection = promise.catch((e: unknown) => e)

    // First poll completes: status is processing, setTimeout scheduled
    await vi.advanceTimersByTimeAsync(0)
    expect(onUpdate).toHaveBeenCalledWith(processingStatus)

    // Abort before the next poll fires
    controller.abort()

    await vi.advanceTimersByTimeAsync(1500)
    const error = await rejection
    expect(error).toBeInstanceOf(DOMException)
    expect((error as DOMException).name).toBe('AbortError')
  })

  it('rejects when onUpdate callback throws on completed', async () => {
    const completedStatus = {
      job_id: 'abc',
      status: 'completed' as const,
      progress: 100,
      message: 'Done',
      completed_at: '2026-01-01',
      download_url: '/download/abc',
      processing_time: 5.0,
    }
    mockFetchResponse(completedStatus)

    const onUpdate = vi.fn().mockImplementation(() => {
      throw new Error('render crashed')
    })
    const promise = pollUntilDone('abc', onUpdate)
    const rejection = promise.catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('render crashed')
  })

  it('rejects when onUpdate throws mid-sequence and stops polling', async () => {
    const processingStatus = {
      job_id: 'abc',
      status: 'processing' as const,
      progress: 50,
      message: 'Working...',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }

    globalThis.fetch = vi.fn()
      .mockResolvedValueOnce({ ok: true, status: 200, json: () => Promise.resolve(processingStatus) })
      .mockResolvedValueOnce({ ok: true, status: 200, json: () => Promise.resolve(processingStatus) })

    const onUpdate = vi.fn().mockImplementation(() => {
      throw new Error('state update failed')
    })
    const promise = pollUntilDone('abc', onUpdate)
    const rejection = promise.catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error.message).toBe('state update failed')
    // Should not have scheduled a second poll
    expect(globalThis.fetch).toHaveBeenCalledTimes(1)
  })

  it('rejects after MAX_POLL_DURATION timeout', async () => {
    const processingStatus = {
      job_id: 'abc',
      status: 'processing' as const,
      progress: 50,
      message: 'Working...',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: () => Promise.resolve(processingStatus),
    })

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)
    const rejection = promise.catch((e: Error) => e)

    // Advance past the 5-minute timeout (300,000ms)
    await vi.advanceTimersByTimeAsync(301_500)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('Processing timed out')
  })

  it('rejects on unknown job status', async () => {
    const unknownStatus = {
      job_id: 'abc',
      status: 'exploded' as unknown as 'processing',
      progress: 0,
      message: 'Boom',
      completed_at: null,
      download_url: null,
      processing_time: null,
    }
    mockFetchResponse(unknownStatus)

    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)
    const rejection = promise.catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('Unexpected job status: exploded')
  })

  it('rejects immediately if signal already aborted', async () => {
    const controller = new AbortController()
    controller.abort()

    const onUpdate = vi.fn()
    await expect(
      pollUntilDone('abc', onUpdate, controller.signal),
    ).rejects.toThrow('aborted')
  })
})

describe('pollUntilDone on HTTP 429', () => {
  const throttled = { ok: false, status: 429, json: () => Promise.resolve({}) }

  function statusResponse(status: 'processing' | 'completed'): object {
    const body = {
      job_id: 'abc',
      status,
      progress: status === 'completed' ? 100 : 50,
      message: status,
      completed_at: status === 'completed' ? '2026-01-01' : null,
      download_url: status === 'completed' ? '/download/abc' : null,
      processing_time: status === 'completed' ? 5.0 : null,
    }
    return { ok: true, status: 200, json: () => Promise.resolve(body) }
  }

  // Records the fake-clock time of each fetch, so tests can read the waits between them.
  function fetchSequence(responses: object[], fallback: object = throttled): number[] {
    const calls: number[] = []
    let next = 0
    globalThis.fetch = vi.fn().mockImplementation(() => {
      calls.push(Date.now())
      const response = next < responses.length ? responses[next] : fallback
      next += 1
      return Promise.resolve(response)
    })
    return calls
  }

  function gaps(calls: number[]): number[] {
    return calls.slice(1).map((t, i) => t - calls[i])
  }

  beforeEach(() => {
    vi.restoreAllMocks()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('keeps polling after a 429 and resolves when the job completes', async () => {
    fetchSequence([throttled, statusResponse('completed')])
    const onUpdate = vi.fn()
    const promise = pollUntilDone('abc', onUpdate)

    await vi.advanceTimersByTimeAsync(1499)
    expect(globalThis.fetch).toHaveBeenCalledTimes(1)

    await vi.advanceTimersByTimeAsync(1)
    const result = await promise
    expect(result.status).toBe('completed')
    expect(globalThis.fetch).toHaveBeenCalledTimes(2)
    expect(onUpdate).toHaveBeenCalledTimes(1)
  })

  it('doubles the wait after each consecutive 429, up to 10 s', async () => {
    const calls = fetchSequence([])
    const controller = new AbortController()
    const rejection = pollUntilDone('abc', vi.fn(), controller.signal).catch((e: unknown) => e)

    await vi.advanceTimersByTimeAsync(30_500)
    controller.abort()
    await rejection

    expect(gaps(calls)).toEqual([1500, 3000, 6000, 10_000, 10_000])
  })

  it('goes back to the normal interval after a successful status', async () => {
    const calls = fetchSequence([
      throttled,
      throttled,
      statusResponse('processing'),
      throttled,
      statusResponse('completed'),
    ])
    const promise = pollUntilDone('abc', vi.fn())

    await vi.advanceTimersByTimeAsync(7500)
    await promise

    expect(gaps(calls)).toEqual([1500, 3000, 1500, 1500])
  })

  it('still times out when every check is throttled', async () => {
    fetchSequence([])
    const rejection = pollUntilDone('abc', vi.fn()).catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(311_000)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('Processing timed out')
  })

  it('still rejects at once on other HTTP errors', async () => {
    fetchSequence([], { ok: false, status: 500, json: () => Promise.resolve({ detail: 'Internal error' }) })
    const rejection = pollUntilDone('abc', vi.fn()).catch((e: unknown) => e)

    await vi.advanceTimersByTimeAsync(0)
    const error = await rejection
    expect(error).toBeInstanceOf(HttpError)
    expect((error as HttpError).status).toBe(500)

    await vi.advanceTimersByTimeAsync(10_000)
    expect(globalThis.fetch).toHaveBeenCalledTimes(1)
  })

  it('rejects with AbortError when aborted during a backoff wait', async () => {
    fetchSequence([])
    const controller = new AbortController()
    const rejection = pollUntilDone('abc', vi.fn(), controller.signal).catch((e: unknown) => e)

    await vi.advanceTimersByTimeAsync(0)
    controller.abort()
    await vi.advanceTimersByTimeAsync(20_000)

    const error = await rejection
    expect(error).toBeInstanceOf(DOMException)
    expect((error as DOMException).name).toBe('AbortError')
    expect(globalThis.fetch).toHaveBeenCalledTimes(1)
  })
})

describe('uploadAudioViaGrant', () => {
  const grant = {
    upload_id: 'u-1',
    url: 'https://harmony-uploads.s3.amazonaws.com/',
    fields: { key: 'uploads/u-1', 'x-amz-meta-ext': '.wav', policy: 'p', 'x-amz-signature': 's' },
    expires_in: 300,
    max_bytes: 50 * 1024 * 1024,
  }
  const started = { job_id: 'j-1', status: 'completed', message: 'Denoising complete' }

  function json(data: unknown, ok = true, status = 200): object {
    return { ok, status, json: () => Promise.resolve(data), text: () => Promise.resolve('') }
  }

  function xml(body: string, status: number): object {
    return { ok: false, status, json: () => Promise.reject(new Error('xml')), text: () => Promise.resolve(body) }
  }

  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('asks for a grant, posts the file to storage, then starts the job', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json(grant))
      .mockResolvedValueOnce({ ok: true, status: 204 })
      .mockResolvedValueOnce(json(started))
    globalThis.fetch = fetchMock
    const file = new File(['audio data'], 'Primrose.mp3', { type: 'audio/mpeg' })
    const controller = new AbortController()

    const result = await uploadAudioViaGrant(file, controller.signal)

    expect(result).toEqual(started)
    expect(fetchMock).toHaveBeenCalledTimes(3)
    const [grantUrl, grantInit] = fetchMock.mock.calls[0]
    expect(grantUrl).toBe('/api/v1/uploads')
    expect(grantInit.method).toBe('POST')
    expect(JSON.parse(grantInit.body)).toEqual({ filename: 'Primrose.mp3' })
    const [storageUrl, storageInit] = fetchMock.mock.calls[1]
    expect(storageUrl).toBe(grant.url)
    expect(storageInit.method).toBe('POST')
    const form = storageInit.body as FormData
    // S3 reads the policy fields first; the file must be the last field
    expect([...form.keys()]).toEqual([...Object.keys(grant.fields), 'file'])
    expect(form.get('file')).toBe(file)
    const [startUrl, startInit] = fetchMock.mock.calls[2]
    expect(startUrl).toBe('/api/v1/uploads/u-1/denoise')
    expect(startInit.method).toBe('POST')
    for (const [, init] of fetchMock.mock.calls) {
      expect(init.signal).toBe(controller.signal)
    }
  })

  it('shows the backend reason when the grant is refused, and posts nothing', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(json({ detail: 'Unsupported format: .txt' }, false, 400))
    globalThis.fetch = fetchMock
    const file = new File(['x'], 'notes.txt', { type: 'text/plain' })

    await expect(uploadAudioViaGrant(file)).rejects.toThrow('Unsupported format: .txt')
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('says the restorer is busy when the grant request is throttled, and posts nothing', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(json(LAMBDA_THROTTLE_BODY, false, 429))
    globalThis.fetch = fetchMock
    const file = new File(['x'], 'a.wav', { type: 'audio/wav' })

    await expect(uploadAudioViaGrant(file)).rejects.toThrow(BUSY_MESSAGE)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('names the size limit when storage refuses the file as too large', async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(json(grant))
      .mockResolvedValueOnce(xml('<Error><Code>EntityTooLarge</Code></Error>', 400))
    const file = new File(['x'], 'big.wav', { type: 'audio/wav' })

    await expect(uploadAudioViaGrant(file)).rejects.toThrow('File too large (max 50 MB)')
  })

  it('reports any other storage refusal as a failed upload', async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(json(grant))
      .mockResolvedValueOnce(xml('<Error><Code>AccessDenied</Code></Error>', 403))
    const file = new File(['x'], 'a.wav', { type: 'audio/wav' })

    await expect(uploadAudioViaGrant(file)).rejects.toThrow('Upload to storage failed')
  })

  it('shows the backend reason when the start is refused', async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(json(grant))
      .mockResolvedValueOnce({ ok: true, status: 204 })
      .mockResolvedValueOnce(json({ detail: 'Upload expired. Upload the file again.' }, false, 410))
    const file = new File(['x'], 'a.wav', { type: 'audio/wav' })

    await expect(uploadAudioViaGrant(file)).rejects.toThrow('Upload expired. Upload the file again.')
  })
})

describe('uploadAudioViaGrant when the start is throttled', () => {
  const grant = {
    upload_id: 'u-1',
    url: 'https://harmony-uploads.s3.amazonaws.com/',
    fields: { key: 'uploads/u-1', policy: 'p' },
    expires_in: 300,
    max_bytes: 4 * 1024 * 1024,
  }
  const started = { job_id: 'j-1', status: 'completed', message: 'Denoising complete' }
  const throttled = { ok: false, status: 429, json: () => Promise.resolve(LAMBDA_THROTTLE_BODY) }

  function ok(data: unknown): object {
    return { ok: true, status: 200, json: () => Promise.resolve(data) }
  }

  // Answers the grant and the storage POST, then each start with the next response.
  // Returns the fake-clock time of each start request.
  function startSequence(starts: object[], fallback: object = throttled): number[] {
    const startTimes: number[] = []
    let next = 0
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url === '/api/v1/uploads') return Promise.resolve(ok(grant))
      if (url === grant.url) return Promise.resolve({ ok: true, status: 204 })
      startTimes.push(Date.now())
      const response = next < starts.length ? starts[next] : fallback
      next += 1
      return Promise.resolve(response)
    })
    return startTimes
  }

  function storagePosts(): number {
    const calls = vi.mocked(globalThis.fetch).mock.calls
    return calls.filter(([url]) => url === grant.url).length
  }

  const file = new File(['x'], 'a.wav', { type: 'audio/wav' })

  beforeEach(() => {
    vi.restoreAllMocks()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('starts the same upload again after a throttled start, without uploading again', async () => {
    const startTimes = startSequence([throttled, ok(started)])
    const promise = uploadAudioViaGrant(file)

    await vi.advanceTimersByTimeAsync(1500)
    expect(await promise).toEqual(started)
    expect(startTimes.length).toBe(2)
    expect(startTimes[1] - startTimes[0]).toBe(1500)
    expect(storagePosts()).toBe(1)
  })

  it('stops after two minutes of throttled starts and says the restorer is busy', async () => {
    const startTimes = startSequence([])
    const rejection = uploadAudioViaGrant(file).catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(130_000)
    const error = await rejection
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe(BUSY_MESSAGE)
    // Waits of 1.5, 3 and 6 s, then 10 s each, until 120 s have passed:
    // the 15th start is answered at 120.5 s and is the last.
    expect(startTimes.length).toBe(15)
    expect(startTimes[startTimes.length - 1] - startTimes[0]).toBe(120_500)

    await vi.advanceTimersByTimeAsync(60_000)
    expect(startTimes.length).toBe(15)
    expect(storagePosts()).toBe(1)
  })

  it("does not retry a 429 that carries the backend's own reason", async () => {
    const limited = {
      ok: false,
      status: 429,
      json: () => Promise.resolve({ detail: 'Too many requests. Try again later.' }),
    }
    const startTimes = startSequence([limited])
    const rejection = uploadAudioViaGrant(file).catch((e: Error) => e)

    await vi.advanceTimersByTimeAsync(0)
    expect((await rejection).message).toBe('Too many requests. Try again later.')
    await vi.advanceTimersByTimeAsync(20_000)
    expect(startTimes.length).toBe(1)
  })

  it('rejects with AbortError when aborted while waiting to start again', async () => {
    const startTimes = startSequence([])
    const controller = new AbortController()
    const rejection = uploadAudioViaGrant(file, controller.signal).catch((e: unknown) => e)

    await vi.advanceTimersByTimeAsync(0)
    expect(startTimes.length).toBe(1)
    controller.abort()
    await vi.advanceTimersByTimeAsync(20_000)

    const error = await rejection
    expect(error).toBeInstanceOf(DOMException)
    expect((error as DOMException).name).toBe('AbortError')
    expect(startTimes.length).toBe(1)
  })
})
