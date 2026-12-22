import { request } from "./api";

function fail(payload: unknown) {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify(payload), { status: 422 }),
      ),
  );
}

it("identifies the camera setting without copying input data into a save error", async () => {
  fail({
    detail: [
      {
        loc: ["body", "cameras", 0, "confidence_threshold"],
        msg: "Input should be less than or equal to 1",
        input: 1.15,
      },
    ],
  });
  await expect(request("/api/projects/p", { method: "PUT" })).rejects.toThrow(
    "Project not saved. Camera 1, confidence threshold must be less than or equal to 1. Correct the setting and try again.",
  );
});

it("explains a duplicate source when the validation error applies to the whole project", async () => {
  fail({
    detail: [
      {
        loc: ["body"],
        msg: "Value error, Each camera and source must be unique within the project.",
        input: { data: "private" },
      },
    ],
  });
  await expect(request("/api/projects", { method: "POST" })).rejects.toThrow(
    "Project not saved. Each camera and source must be unique within the project. Correct the setting and try again.",
  );
});

it("preserves backend messages and ignores unrecognized detail structures", async () => {
  fail({ detail: "Select a source first." });
  await expect(request("/api/sources")).rejects.toThrow(
    "Select a source first.",
  );
  fail({ error: { message: "Model file is missing." } });
  await expect(request("/api/models")).rejects.toThrow(
    "Model file is missing.",
  );
  fail({ detail: [{ input: "private" }] });
  await expect(request("/api/projects")).rejects.toThrow(
    "Request failed (422)",
  );
});
