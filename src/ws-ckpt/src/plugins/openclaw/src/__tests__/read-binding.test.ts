import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { BtrfsManager } from "../btrfs-manager.js";
import { CommandExecutor } from "../commands.js";
import { handleDiff, handleListCheckpoints, handleRollback, handleStatus } from "../handlers.js";
import { beginWorkspaceSetup, pluginState } from "../state.js";

const ok = (stdout: string) => ({ stdout, stderr: "", exitCode: 0 });
const original = { ...pluginState };

async function bind(workspace: string, manager = pluginState.manager!) {
  pluginState.resolvedConfig!.workspace = workspace;
  expect(await manager.initialize(workspace)).toBe(true);
  pluginState.manager = manager;
}

beforeEach(async () => {
  vi.spyOn(CommandExecutor.prototype, "init").mockResolvedValue(ok(""));
  vi.spyOn(CommandExecutor.prototype, "list").mockResolvedValue(ok("[]"));
  vi.spyOn(CommandExecutor.prototype, "diff").mockResolvedValue(ok("new diff"));
  vi.spyOn(CommandExecutor.prototype, "status").mockResolvedValue(ok("new status"));
  vi.spyOn(CommandExecutor.prototype, "rollback").mockResolvedValue(ok("new preview"));
  const config = { workspace: "/a", autoCheckpoint: false };
  pluginState.resolvedConfig = config;
  pluginState.environmentReady = true;
  await bind("/a", new BtrfsManager(config));
});

afterEach(() => {
  vi.restoreAllMocks();
  Object.assign(pluginState, original);
});

function startReads() {
  let release!: () => void;
  const barrier = new Promise<void>((resolve) => { release = resolve; });
  const cli = CommandExecutor.prototype;
  vi.mocked(cli.diff).mockReturnValueOnce(barrier.then(() => ok("first diff")));
  vi.mocked(cli.status).mockReturnValueOnce(barrier.then(() => ok("first status")));
  vi.mocked(cli.list).mockReturnValueOnce(barrier.then(() => ok('[{"snapshot":"first-list"}]')));
  vi.mocked(cli.rollback).mockReturnValueOnce(barrier.then(() => ok("first preview")));
  const replies = Promise.all([
    handleDiff("snap"), handleStatus(), handleListCheckpoints(),
    handleRollback("snap", undefined, undefined, true),
  ]);
  return () => {
    release();
    return replies;
  };
}

it.each(["switch", "round trip", "new manager", "pending setup"])(
  "discards replies from the previous workspace on %s",
  async (scenario) => {
    const finish = startReads();
    let endSetup: (() => void) | undefined;
    if (scenario === "pending setup") {
      endSetup = beginWorkspaceSetup("config");
      pluginState.resolvedConfig!.workspace = "/b";
    } else if (scenario === "new manager") {
      await bind("/a", new BtrfsManager(pluginState.resolvedConfig!));
    } else {
      await bind("/b");
      if (scenario === "round trip") await bind("/a");
    }
    const results = await finish();
    endSetup?.();
    for (const result of results) {
      expect(result.isError).toBe(true);
      expect(result.text).toMatch(/retry/i);
      expect(result.text).not.toContain("first");
    }
  },
);

it("keeps reads across a successful refresh of the same binding", async () => {
  const finish = startReads();
  await bind("/a");
  const results = await finish();
  for (const result of results) {
    expect(result.isError).toBe(false);
    expect(result.text).toContain("first");
  }
});

it("keeps an explicit preview when the default changes but drops a late default error", async () => {
  let release!: () => void;
  const barrier = new Promise<void>((resolve) => { release = resolve; });
  const rollback = vi.mocked(CommandExecutor.prototype.rollback);
  rollback.mockReturnValueOnce(barrier.then(() => ok("selected preview")));
  rollback.mockReturnValueOnce(barrier.then(() => ({
    stdout: "", stderr: "old workspace unavailable", exitCode: 1,
  })));
  const explicit = handleRollback("snap", "/a", undefined, true);
  const implicit = handleRollback(undefined, undefined, 1, true);
  await bind("/b");
  release();
  expect(await explicit).toEqual({ text: "selected preview", isError: false });
  const error = await implicit;
  expect(error.isError).toBe(true);
  expect(error.text).toMatch(/retry/i);
  expect(error.text).not.toContain("old workspace");
  expect(rollback).toHaveBeenCalledTimes(2);
  expect(rollback).toHaveBeenLastCalledWith("/a", undefined, 1, true);
});

it("reports a completed rollback even if the default changes", async () => {
  let finish!: () => void;
  const rollback = vi.mocked(CommandExecutor.prototype.rollback);
  const started = new Promise<void>((resolve) => {
    rollback.mockImplementationOnce(() => new Promise((done) => {
      finish = () => done(ok(""));
      resolve();
    }));
  });
  const pending = handleRollback("snap");
  await started;
  await bind("/b");
  finish();
  expect(await pending).toEqual({ text: "Rolled back to snap", isError: false });
  expect(rollback).toHaveBeenCalledExactlyOnceWith("/a", "snap", undefined, false);
});

it("drops a late list error and lets the new binding retry", async () => {
  let fail!: (error: Error) => void;
  vi.mocked(CommandExecutor.prototype.list).mockReturnValueOnce(
    new Promise((_, reject) => { fail = reject; }),
  );
  const pending = handleListCheckpoints();
  const endSetup = beginWorkspaceSetup("config");
  pluginState.resolvedConfig!.workspace = "/b";
  fail(new Error("old workspace unavailable"));
  const result = await pending;
  expect(result.isError).toBe(true);
  expect(result.text).toMatch(/retry/i);
  expect(result.text).not.toContain("old workspace");
  await bind("/b");
  endSetup();
  expect((await handleListCheckpoints()).isError).toBe(false);
  expect(CommandExecutor.prototype.list).toHaveBeenLastCalledWith("/b", "json");
});
