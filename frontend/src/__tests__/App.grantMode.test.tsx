import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import App from '../App';

vi.mock('../config', () => ({
  MAX_UPLOAD_MB: 50,
  MAX_UPLOAD_BYTES: 50 * 1024 * 1024,
  UPLOAD_MODE: 'grant',
}));

vi.mock('../api/client', () => ({
  uploadAudio: vi.fn(),
  uploadAudioViaGrant: vi.fn(),
  pollUntilDone: vi.fn(),
  getDownloadUrl: vi.fn((id: string, format = 'wav') => `/api/v1/download/${id}?format=${format}`),
}));

vi.mock('../hooks/useAudioDecoder', () => ({
  useAudioDecoder: (file: File | null) => ({
    waveform: file ? { peaks: new Float32Array([0.5, 0.8]), duration: 2 } : null,
    error: null,
  }),
  decodeBlobToWaveform: vi.fn().mockResolvedValue({ peaks: new Float32Array(0), duration: 0 }),
}));

vi.mock('../components/TapeStrip', () => ({
  TapeStrip: () => <div data-testid="tape-strip">TapeStrip</div>,
}));

globalThis.fetch = vi.fn().mockResolvedValue({
  ok: true,
  status: 200,
  blob: () => Promise.resolve(new Blob(['audio'])),
});
globalThis.URL.createObjectURL = vi.fn(() => 'blob:mock');
globalThis.URL.revokeObjectURL = vi.fn();

import { uploadAudio, uploadAudioViaGrant, pollUntilDone } from '../api/client';

describe('App with VITE_UPLOAD_MODE=grant', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('uploads through a grant instead of posting the file to the backend', async () => {
    vi.mocked(uploadAudioViaGrant).mockResolvedValue({
      job_id: 'g-1',
      status: 'completed',
      message: 'Denoising complete',
    });
    vi.mocked(pollUntilDone).mockImplementation(async (jobId, onUpdate) => {
      const result = {
        job_id: jobId,
        status: 'completed' as const,
        progress: 100,
        message: 'Done',
        completed_at: null,
        download_url: `/api/v1/download/${jobId}`,
        processing_time: 1.0,
      };
      onUpdate(result);
      return result;
    });

    vi.useFakeTimers();
    render(<App />);
    const input = document.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File(['audio-data'], 'song.wav', { type: 'audio/wav' });
    Object.defineProperty(file, 'size', { value: 1024 });
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
      await vi.advanceTimersByTimeAsync(5100);
    });
    vi.useRealTimers();

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /enhance/i }));
    });

    await waitFor(() => {
      expect(uploadAudioViaGrant).toHaveBeenCalledTimes(1);
    });
    expect(vi.mocked(uploadAudioViaGrant).mock.calls[0][0]).toBe(file);
    expect(uploadAudio).not.toHaveBeenCalled();
  });
});
