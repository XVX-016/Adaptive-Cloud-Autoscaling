export const MAX_TRACE_ROWS = 5000;
export const DEFAULT_RESAMPLE_STEPS = 500;

export interface ParsedTrace {
  rawRows: number;
  requests: number[];
  resampled: number[];
  minutesPerStep: number | null;
}

export function resampleToFixedSteps(
  values: number[],
  targetSteps: number = DEFAULT_RESAMPLE_STEPS
): number[] {
  if (values.length === 0) return [];
  if (values.length === 1) {
    return Array.from({ length: targetSteps }, () => values[0]);
  }
  if (values.length === targetSteps) {
    return [...values];
  }

  const result: number[] = [];
  const n = values.length;
  for (let i = 0; i < targetSteps; i++) {
    const pos = (i * (n - 1)) / (targetSteps - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(n - 1, Math.ceil(pos));
    const frac = pos - lo;
    const interpolated = values[lo] * (1 - frac) + values[hi] * frac;
    result.push(Number(interpolated.toFixed(4)));
  }
  return result;
}

export function parseAndValidateTraceCsv(
  csvText: string,
  targetSteps: number = DEFAULT_RESAMPLE_STEPS
): ParsedTrace {
  const lines = csvText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length < 2) {
    throw new Error(
      "CSV must include a header row (timestamp,requests) and at least one data row."
    );
  }

  const headerCols = lines[0].split(",").map((col) => col.trim().toLowerCase());
  const tsIdx = headerCols.indexOf("timestamp");
  const reqIdx = headerCols.indexOf("requests");

  if (tsIdx === -1 || reqIdx === -1) {
    throw new Error(
      `Invalid CSV header. Expected columns "timestamp" and "requests", found: ${lines[0]}`
    );
  }

  const dataLines = lines.slice(1);
  if (dataLines.length > MAX_TRACE_ROWS) {
    throw new Error(
      `CSV exceeds maximum allowed ${MAX_TRACE_ROWS} rows (found ${dataLines.length}).`
    );
  }

  const requests: number[] = [];
  const timestamps: string[] = [];
  for (let i = 0; i < dataLines.length; i++) {
    const cols = dataLines[i].split(",").map((c) => c.trim());
    if (cols.length <= Math.max(tsIdx, reqIdx)) {
      throw new Error(`Malformed row at line ${i + 2}: missing columns.`);
    }
    const rawTs = cols[tsIdx];
    const rawReq = cols[reqIdx];
    if (!rawTs) {
      throw new Error(`Empty timestamp at line ${i + 2}.`);
    }
    const num = Number(rawReq);
    if (!rawReq || !Number.isFinite(num) || num < 0) {
      throw new Error(
        `Invalid non-negative numeric "requests" value at line ${i + 2}: "${rawReq}".`
      );
    }
    timestamps.push(rawTs);
    requests.push(num);
  }

  let minutesPerStep: number | null = null;
  if (timestamps.length >= 2 && targetSteps >= 2) {
    const firstMs = Date.parse(timestamps[0]);
    const lastMs = Date.parse(timestamps[timestamps.length - 1]);
    if (Number.isFinite(firstMs) && Number.isFinite(lastMs) && lastMs > firstMs) {
      minutesPerStep = (lastMs - firstMs) / 60000 / (targetSteps - 1);
    }
  }

  return {
    rawRows: requests.length,
    requests,
    resampled: resampleToFixedSteps(requests, targetSteps),
    minutesPerStep,
  };
}
