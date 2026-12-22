"""Traffic pod program. Read per-window request counts from stdin."""

import asyncio
import json
import sys
import time


async def replay(counts: list[int], interval: float) -> None:
    """Issue evenly spaced requests and report per-window completions."""
    pending = set()
    times = []
    errors = 0

    async def request() -> None:
        """Measure end-to-end latency including connection setup."""
        nonlocal errors
        start = time.monotonic()
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection("cpu", 8000), 5)
            try:
                writer.write(b"GET / HTTP/1.0\r\nHost: cpu\r\n\r\n")
                await writer.drain()
                status = await asyncio.wait_for(reader.readline(), 5)
                if b" 204 " not in status:
                    raise ValueError(status)
                times.append(1000 * (time.monotonic() - start))
            finally:
                writer.close()
        except (OSError, TimeoutError, ValueError):
            errors += 1

    origin = time.monotonic()
    for step, count in enumerate(counts):
        for j in range(count):
            await asyncio.sleep(max(0, origin + (step + j / count) * interval - time.monotonic()))
            task = asyncio.create_task(request())
            pending.add(task)
            task.add_done_callback(pending.discard)
        await asyncio.sleep(max(0, origin + (step + 1) * interval - time.monotonic()))
        print(json.dumps([step, time.time(), count, len(pending), errors, times]), flush=True)
        times.clear()
        errors = 0
    await asyncio.gather(*pending)


if __name__ == "__main__":
    asyncio.run(replay(*json.load(sys.stdin)))
