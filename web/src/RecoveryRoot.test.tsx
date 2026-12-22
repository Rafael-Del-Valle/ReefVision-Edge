import { act, waitFor } from "@testing-library/react";

vi.mock("./App", () => ({
  App: () => {
    throw new Error("Generated render fixture");
  },
}));

test("a dashboard render exception keeps a recovery interface on screen", async () => {
  document.body.innerHTML = '<div id="root"></div>';
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response("{}")),
  );
  vi.spyOn(console, "error").mockImplementation(() => {});
  await act(async () => {
    await import("./main");
  });
  await waitFor(() => {
    expect(document.getElementById("root")).toHaveTextContent(
      "Interface recovery",
    );
  });
});
