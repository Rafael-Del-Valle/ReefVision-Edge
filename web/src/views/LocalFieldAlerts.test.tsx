import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { LocalFieldAlerts } from "./LocalFieldAlerts";
import { field } from "../field";

vi.mock("../field", () => ({ field: vi.fn() }));
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

it("sounds once for a new warning after opt-in and keeps the existing log quiet", async () => {
  vi.useFakeTimers();
  const start = vi.fn();
  class Audio {
    state = "running";
    currentTime = 0;
    resume = async () => {};
    close = async () => {};
    createOscillator() {
      return {
        frequency: { value: 0 },
        connect: vi.fn(),
        start,
        stop: vi.fn(),
      };
    }
    createGain() {
      return {
        gain: {
          setValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn(),
      };
    }
  }
  vi.stubGlobal("AudioContext", Audio);
  const old = {
    id: "old",
    severity: "critical",
    kind: "Earlier event",
    camera: "A",
  };
  const fresh = {
    id: "new",
    severity: "warning",
    kind: "Plot change",
    camera: "A",
  };
  vi.mocked(field).mockResolvedValueOnce([old]).mockResolvedValue([fresh, old]);
  render(<LocalFieldAlerts run="fixture" />);
  expect(field).toHaveBeenCalledTimes(0);
  await act(async () => {
    fireEvent.click(screen.getByRole("checkbox"));
  });
  expect(start).toHaveBeenCalledTimes(0);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2100);
  });
  expect(screen.getByRole("status")).toHaveTextContent("Plot change");
  expect(start).toHaveBeenCalledTimes(1);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2100);
  });
  expect(start).toHaveBeenCalledTimes(1);
  await act(async () => {
    fireEvent.click(screen.getByRole("checkbox"));
  });
  const checks = vi.mocked(field).mock.calls.length;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2100);
  });
  expect(field).toHaveBeenCalledTimes(checks);
});
