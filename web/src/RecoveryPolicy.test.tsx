import { act, fireEvent, render, screen } from "@testing-library/react";
import { RecoveryRoot } from "./RecoveryRoot";

test("pauses automatic remounts after two failures and honors manual recovery", async () => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json({ instance: "service-a", desktop: false })),
  );
  let fail = true;
  function View() {
    if (fail) throw new TypeError("generated private path");
    return <p>Recovered dashboard</p>;
  }
  try {
    render(
      <RecoveryRoot>
        <View />
      </RecoveryRoot>,
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1501);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3001);
    });
    expect(
      screen.getByText(/Automatic retries have paused/),
    ).toBeInTheDocument();
    fail = false;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60000);
    });
    expect(screen.queryByText("Recovered dashboard")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Reopen interface" }));
    expect(screen.getByText("Recovered dashboard")).toBeInTheDocument();
    const calls = vi
      .mocked(fetch)
      .mock.calls.filter(([url]) => url === "/api/recovery/fault");
    expect(calls.length).toBeGreaterThan(0);
    expect(
      calls.every(
        ([, options]) =>
          options?.body === '{"kind":"render-error","error_type":"TypeError"}',
      ),
    ).toBe(true);
  } finally {
    vi.useRealTimers();
  }
});

test("reattaches the interface after a service disconnect and a changed service instance", async () => {
  vi.useFakeTimers();
  let service = "a";
  let mounts = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      if (service === "offline") throw new Error("generated disconnect");
      return Response.json({ instance: service, desktop: false });
    }),
  );
  function View() {
    return (
      <div
        ref={(element) => {
          if (element) mounts += 1;
        }}
      >
        Dashboard
      </div>
    );
  }
  try {
    render(
      <RecoveryRoot>
        <View />
      </RecoveryRoot>,
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    const original = mounts;
    service = "offline";
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting");
    service = "b";
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4100);
    });
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(mounts).toBeGreaterThan(original);
  } finally {
    vi.useRealTimers();
  }
});
