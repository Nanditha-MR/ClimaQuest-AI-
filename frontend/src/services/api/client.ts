import axios, { AxiosError } from 'axios';
import type { ApiErrorBody } from '../../types/api';

const rawBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://127.0.0.1:8000';
export const API_BASE_URL = rawBase.replace(/\/+$/, '');
export const API_V1_URL = `${API_BASE_URL}/api/v1`;

export const apiClient = axios.create({
  baseURL: API_V1_URL,
  timeout: 25000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function extractErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const axErr = err as AxiosError<ApiErrorBody>;
    if (!axErr.response) {
      return `Unable to reach ClimaQuest backend at ${API_BASE_URL}. Ensure the FastAPI server is running.`;
    }
    const status = axErr.response.status;
    const msg = axErr.response.data?.message;
    if (msg) return msg;
    if (status === 404) return 'Requested resource was not found.';
    if (status === 413) return 'Request payload exceeded the server size limit.';
    if (status === 429) return 'Rate limit reached. Please wait a moment and try again.';
    if (status >= 500) return 'Server encountered an error processing the request.';
    return `Request failed with HTTP ${status}.`;
  }
  if (err instanceof Error) return err.message;
  return 'An unexpected error occurred.';
}
