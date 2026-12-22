import { render, screen, waitFor } from "@testing-library/react";

import { FrameSurface, parseFrameHeaders } from "./FrameSurface";

function frameResponse(index = 1, publishedAt = Date.now() / 1000): Response {
  return new Response(new Blob([`frame-${index}`], { type: "image/jpeg" }), {
    status: 200,
    headers: {
      "Content-Type": "image/jpeg",
      "X-Frame-Index": String(index),
      "X-Frame-Published-At": String(publishedAt),
    },
  });
}

function installCanvas(drawImage = vi.fn()) {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage,
  } as unknown as CanvasRenderingContext2D);
  return drawImage;
}

test("treats missing or legacy frame timestamps as unavailable", () => {
  expect(parseFrameHeaders(new Headers())).toEqual({
    frameIndex: null,
    publishedAt: null,
  });
  expect(
    parseFrameHeaders(
      new Headers({
        "X-Frame-Index": "7",
        "X-Frame-Published-At": "0",
      }),
    ),
  ).toEqual({ frameIndex: 7, publishedAt: null });
});

test("keeps one canvas mounted and one frame request in flight", async () => {
  installCanvas();
  let resolveRequest: ((response: Response) => void) | undefined;
  const pending = new Promise<Response>((resolve) => {
    resolveRequest = resolve;
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(() => pending),
  );
  vi.stubGlobal(
    "createImageBitmap",
    vi.fn(async () => ({ width: 1920, height: 1080, close: vi.fn() })),
  );

  const view = render(
    <FrameSurface endpoint="/api/frame" streamKey="camera" label="Camera" />,
  );
  const canvas = await screen.findByRole("img", { name: "Camera" });
  await waitFor(() => expect(fetch).toHaveBeenCalledTimes(1));

  view.rerender(
    <FrameSurface
      endpoint="/api/frame"
      streamKey="camera"
      label="Camera live"
    />,
  );

  expect(screen.getByRole("img", { name: "Camera live" })).toBe(canvas);
  expect(fetch).toHaveBeenCalledTimes(1);
  resolveRequest?.(frameResponse());
});

test("recovers after an initial missing frame", async () => {
  const drawImage = installCanvas();
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValue(frameResponse()),
  );
  vi.stubGlobal(
    "createImageBitmap",
    vi.fn(async () => ({ width: 1920, height: 1080, close: vi.fn() })),
  );

  render(
    <FrameSurface
      endpoint="/api/frame"
      streamKey="camera"
      label="Camera"
      targetFps={120}
    />,
  );

  await waitFor(() => expect(drawImage).toHaveBeenCalled());
  expect(fetch).toHaveBeenCalledTimes(2);
});

test("counts and draws only distinct published frame indexes", async () => {
  vi.useFakeTimers();
  const drawImage = installCanvas();
  const onTelemetry = vi.fn();
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.resolve(frameResponse(9))),
  );
  vi.stubGlobal(
    "createImageBitmap",
    vi.fn(async () => ({ width: 1920, height: 1080, close: vi.fn() })),
  );
  try {
    render(
      <FrameSurface
        endpoint="/api/frame"
        streamKey="camera"
        label="Camera"
        targetFps={10}
        onTelemetry={onTelemetry}
      />,
    );

    await vi.advanceTimersByTimeAsync(1100);
    expect(onTelemetry).toHaveBeenCalled();
    expect(drawImage).toHaveBeenCalledTimes(1);
    expect(createImageBitmap).toHaveBeenCalledTimes(1);
    expect(onTelemetry.mock.calls[0][0].displayedFps).toBeCloseTo(1);
    expect(onTelemetry.mock.calls[0][0].frameIndex).toBe(9);
    expect(onTelemetry.mock.calls[0][0]).toMatchObject({
      frameWidth: 1920,
      frameHeight: 1080,
    });
    const canvas = screen.getByRole("img", { name: "Camera" });
    expect(canvas).toHaveAttribute("width", "1920");
    expect(canvas).toHaveAttribute("height", "1080");
    expect(canvas).toHaveStyle({ aspectRatio: "1920 / 1080" });
  } finally {
    vi.useRealTimers();
  }
});

test("cancels a stale decoded frame when the stream changes", async () => {
  const drawImage = installCanvas();
  let resolveOld: ((bitmap: ImageBitmap) => void) | undefined;
  const oldBitmap = { width: 640, height: 480, close: vi.fn(), id: "old" };
  const newBitmap = { width: 640, height: 480, close: vi.fn(), id: "new" };
  const oldPending = new Promise<ImageBitmap>((resolve) => {
    resolveOld = resolve;
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.resolve(frameResponse())),
  );
  vi.stubGlobal(
    "createImageBitmap",
    vi
      .fn()
      .mockReturnValueOnce(oldPending)
      .mockResolvedValue(newBitmap as unknown as ImageBitmap),
  );

  const view = render(
    <FrameSurface endpoint="/api/old" streamKey="old" label="Preview" />,
  );
  await waitFor(() => expect(createImageBitmap).toHaveBeenCalledTimes(1));
  view.rerender(
    <FrameSurface endpoint="/api/new" streamKey="new" label="Preview" />,
  );
  await waitFor(() => expect(drawImage).toHaveBeenCalled());
  resolveOld?.(oldBitmap as unknown as ImageBitmap);
  await Promise.resolve();

  expect(drawImage).toHaveBeenCalledTimes(1);
  expect(drawImage.mock.calls[0][0]).toBe(newBitmap);
  expect(oldBitmap.close).toHaveBeenCalled();
});

test("completed preview delays release their abort callbacks", async () => {
  vi.useFakeTimers();
  const added = vi.spyOn(AbortSignal.prototype, "addEventListener");
  const removed = vi.spyOn(AbortSignal.prototype, "removeEventListener");
  installCanvas();
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(null, { status: 404 })),
  );
  try {
    const view = render(
      <FrameSurface
        endpoint="/api/frame"
        streamKey="pressure"
        label="Camera"
        targetFps={30}
      />,
    );
    await vi.advanceTimersByTimeAsync(10_000);
    const registrations = added.mock.calls.filter(
      ([name]) => name === "abort",
    ).length;
    const removals = removed.mock.calls.filter(
      ([name]) => name === "abort",
    ).length;
    expect(registrations).toBeGreaterThan(280);
    expect(registrations - removals).toBeLessThanOrEqual(1);
    view.unmount();
  } finally {
    vi.useRealTimers();
  }
});
