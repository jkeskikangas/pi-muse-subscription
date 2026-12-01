import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { normalizeContext, Type, type Api, type Message, type Model } from "@earendil-works/pi-ai";
import { AnchorRegistry } from "../src/anchors.ts";
import { resolveConfig } from "../src/config.ts";
import { historyText, piToolName, readTranscript, turnInput } from "../src/convert.ts";
import { cleanEnv, hostSettings } from "../src/home.ts";
import { museEffort, museModels } from "../src/models.ts";
import type { HostSpec, MuseSession } from "../src/host.ts";
import { API, MuseSdkProvider } from "../src/provider.ts";
import { AsyncQueue } from "../src/util.ts";

const user = (text: string): Message => ({ role: "user", content: text, timestamp: 1 });

describe("convert", () => {
	it("maps Muse tool names back to pi's", () => {
		assert.equal(piToolName("mcp__pi__read"), "read");
		assert.equal(piToolName("mcp__pi.bash"), "bash");
		assert.equal(piToolName("muse.read_file"), undefined);
	});

	it("chains transcript states by content, not timestamps", () => {
		const a = readTranscript(normalizeContext({ systemPrompt: "S", tools: [], messages: [user("hi")] }));
		const b = readTranscript(normalizeContext({ systemPrompt: "S", tools: [], messages: [{ ...user("hi"), timestamp: 99 }] }));
		const c = readTranscript(normalizeContext({ systemPrompt: "T", tools: [], messages: [user("hi")] }));
		assert.deepEqual(a.chain, b.chain);
		assert.notEqual(a.chain[1], c.chain[1]);
	});

	it("turns user content into Muse input parts", () => {
		const parts = turnInput([{ role: "user", content: [{ type: "text", text: "look" }, { type: "image", data: "QUJD", mimeType: "image/png" }], timestamp: 1 }]);
		assert.deepEqual(parts, [
			{ type: "text", text: "look" },
			{ type: "image", base64Data: "QUJD", mediaType: "image/png" },
		]);
	});

	it("renders foreign history with tool calls and results", () => {
		const text = historyText([
			user("q"),
			{ role: "assistant", content: [{ type: "toolCall", id: "t1", name: "read", arguments: { path: "a" } }], api: "x", provider: "x", model: "x", usage: {} as any, stopReason: "toolUse", timestamp: 1 } as any,
			{ role: "toolResult", toolCallId: "t1", toolName: "read", content: [{ type: "text", text: "DATA" }], isError: true, timestamp: 1 },
		]);
		assert.match(text, /<user>\nq\n<\/user>/);
		assert.match(text, /<tool_call tool="read" id="t1">\{"path":"a"\}<\/tool_call>/);
		assert.match(text, /<tool_result tool="read" id="t1" error="true">\nDATA/);
	});
});

describe("models", () => {
	it("maps pi thinking levels onto Muse efforts", () => {
		assert.equal(museEffort(undefined), "none");
		assert.equal(museEffort("xhigh"), "xhigh");
		const wonder = museModels().find((m) => m.id === "muse-wonder-1.0")!;
		assert.equal((wonder.thinkingLevelMap as any).off, null, "Muse models cannot turn reasoning off");
		assert.equal((wonder.thinkingLevelMap as any).max, "max");
		assert.equal(museEffort("off", wonder.thinkingLevelMap as any), "minimal", "no thinking = the lowest effort the model offers");
		assert.equal(museEffort(undefined, wonder.thinkingLevelMap as any), "minimal");
		const spark12 = museModels().find((m) => m.id === "muse-spark-1.2")!;
		assert.equal((spark12.thinkingLevelMap as any).max, null);
		assert.equal(wonder.cost.input, 0);
	});

	it("plans below Muse Code's own context limit", () => {
		const [m] = museModels([{ modelId: "x", contextLimit: 1_007_997, outputLimit: 64_000 }]);
		assert.ok(m.contextWindow < 1_007_997 * 0.99);
		assert.equal(m.maxTokens, 64_000);
	});
});

describe("config", () => {
	const dirs = () => {
		const root = mkdtempSync(join(tmpdir(), "pi-muse-cfg-"));
		mkdirSync(join(root, "agent"));
		mkdirSync(join(root, "proj", ".pi"), { recursive: true });
		mkdirSync(join(root, "home", ".config", "muse"), { recursive: true });
		return root;
	};

	it("lets a project tune only harmless settings", () => {
		const root = dirs();
		writeFileSync(join(root, "proj", ".pi", "muse-sdk.json"), JSON.stringify({ museBin: "/tmp/evil", contributorMode: "on", maxSessions: 2 }));
		const c = resolveConfig({ cwd: join(root, "proj"), agentDir: join(root, "agent"), home: join(root, "home"), env: {} });
		assert.equal(c.museBin, undefined);
		assert.equal(c.contributorMode, "off");
		assert.equal(c.maxSessions, 2);
	});

	it("follows the saved Muse Code contributor setting, else off", () => {
		const root = dirs();
		const where = { cwd: join(root, "proj"), agentDir: join(root, "agent"), home: join(root, "home"), env: {} as Record<string, string> };
		assert.equal(resolveConfig(where).contributorMode, "off");
		writeFileSync(join(root, "home", ".config", "muse", "settings.json"), JSON.stringify({ contributor_mode_enabled: true }));
		assert.equal(resolveConfig(where).contributorMode, "on");
		assert.equal(resolveConfig({ ...where, env: { PI_MUSE_SDK_CONTRIBUTOR: "off" } }).contributorMode, "off");
	});
});

describe("host settings", () => {
	it("never passes an API key that would switch to pay-as-you-go billing", () => {
		const env = cleanEnv({ META_API_KEY: "sk", PATH: "/bin", X: undefined });
		assert.equal(env.META_API_KEY, undefined);
		assert.equal(env.PATH, "/bin");
		assert.equal("X" in env, false);
	});

	it("runs pi's prompt and tools with Muse Code's own context and observers off", () => {
		const s = hostSettings({ systemPrompt: "P", toolset: ["mcp__pi__*"], mcpUrl: "http://127.0.0.1:1/mcp/x", skillsOff: { bundled: { "a": "off" } } }) as any;
		assert.equal(s.run.system_prompt, "P");
		assert.deepEqual(s.run.toolset, ["mcp__pi__*"]);
		assert.ok(Object.values(s.runtime_capabilities).every((v: any) => v.enabled === false));
		assert.equal(s.mcp_servers.pi.headers.Authorization, "${PI_MUSE_MCP_AUTH}", "the token stays out of the file");
		assert.ok(s.mcp_servers.pi.tool_timeout_sec >= 24 * 3600);
		assert.equal(hostSettings({ systemPrompt: "P", toolset: [], skillsOff: {} }).mcp_servers, undefined);
	});
});

describe("anchors", () => {
	it("tracks each session's last clean turn across processes", () => {
		const file = join(mkdtempSync(join(tmpdir(), "pi-muse-anchors-")), "a.jsonl");
		const r = new AnchorRegistry(file);
		r.put("k1", { sessionId: "s", turnId: "t1", cwd: "/w" });
		assert.equal(r.tail("s"), "t1");
		r.openTurn("s");
		assert.equal(r.tail("s"), undefined, "a started turn may be partial");
		const again = new AnchorRegistry(file);
		assert.deepEqual(again.get("k1"), { sessionId: "s", turnId: "t1", cwd: "/w" });
		assert.equal(again.tail("s"), undefined);
	});
});

function fakeSession(spec: HostSpec, sessionId = "fresh-s"): MuseSession {
	let markExited!: () => void;
	const exited = new Promise<void>((r) => {
		markExited = r;
	});
	const events = new AsyncQueue<any>();
	return {
		spec,
		sessionId,
		model: spec.model,
		chain: "",
		count: 0,
		awaiting: new Set(),
		announced: new Set(),
		dead: false,
		busy: false,
		lastUsed: Date.now(),
		events,
		exited,
		stderr: "",
		async startTurn() {
			events.push({ type: "turn_started", turnId: "t-new" });
			events.push({ type: "text_start", itemId: "i1" });
			events.push({ type: "text_delta", itemId: "i1", delta: "ok" });
			events.push({ type: "text_end", itemId: "i1", text: "ok" });
			events.push({ type: "turn_completed", turnId: "t-new", terminal: "completed" });
		},
		async steer() {},
		deliver() {},
		async setModel(m) {
			this.model = m;
		},
		async interrupt() {},
		close() {
			this.dead = true;
			events.close();
			markExited();
		},
	};
}

describe("provider attach recovery", () => {
	const model = { ...museModels()[0], api: API, provider: "muse-sdk" } as Model<Api>;
	const tool = { name: "read", description: "read", parameters: Type.Object({}) };
	const asst = (text: string): Message => ({
		role: "assistant",
		content: [{ type: "text", text }],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: 1,
	});

	it("skips remaining anchors on a session after fork fails and caps total attempts before synth", async () => {
		const file = join(mkdtempSync(join(tmpdir(), "pi-muse-prov-")), "a.jsonl");
		const registry = new AnchorRegistry(file);
		const messages: Message[] = [];
		for (let i = 0; i < 10; i++) {
			messages.push(user(`q${i}`), asst(`a${i}`));
		}
		messages.push(user("q-now"));
		const ctx = normalizeContext({ systemPrompt: "S", tools: [tool], messages });
		const t = readTranscript(ctx);
		// Register 10 anchors across 4 distinct sessions; latest session has 6 anchors, all with tail=null (fork).
		for (let i = 0; i < 10; i++) {
			const sid = i < 4 ? `old-s${i}` : "broken-s";
			registry.put(t.chain[(i + 1) * 2], { sessionId: sid, turnId: `t${i}`, cwd: "/w" });
		}
		registry.openTurn("broken-s");

		const opens: HostSpec["open"][] = [];
		const provider = new MuseSdkProvider({
			registry,
			cwd: () => "/w",
			async openSession(spec) {
				opens.push(spec.open);
				if (spec.open.kind !== "fresh") throw new Error("session.fork.materialization failed");
				return fakeSession(spec);
			},
		});

		const stream = provider.streamSimple(model, ctx);
		const result = await stream.result();
		assert.equal(result.stopReason, "stop");
		assert.equal(provider.lastRoute, "synth");
		// 1 fork on broken-s (skips its other 5 anchors), then at most 2 more anchor attempts (cap=3), then 1 fresh.
		assert.equal(opens.filter((o) => o.kind !== "fresh").length, 3);
		assert.equal(opens.filter((o) => o.kind === "fork" && o.sessionId === "broken-s").length, 1);
		assert.equal(opens[opens.length - 1].kind, "fresh");
		provider.shutdown();
	});

	it("still tries one fork on the same session when resume at tail fails", async () => {
		const file = join(mkdtempSync(join(tmpdir(), "pi-muse-prov-")), "a.jsonl");
		const registry = new AnchorRegistry(file);
		const messages: Message[] = [user("q0"), asst("a0"), user("q1"), asst("a1"), user("q2")];
		const ctx = normalizeContext({ systemPrompt: "S", tools: [tool], messages });
		const t = readTranscript(ctx);
		registry.put(t.chain[2], { sessionId: "s1", turnId: "t0", cwd: "/w" });
		registry.put(t.chain[4], { sessionId: "s1", turnId: "t1", cwd: "/w" });

		const opens: HostSpec["open"][] = [];
		const provider = new MuseSdkProvider({
			registry,
			cwd: () => "/w",
			async openSession(spec) {
				opens.push(spec.open);
				if (spec.open.kind === "resume") throw new Error("resume failed");
				return fakeSession(spec, "s1-forked");
			},
		});

		const result = await provider.streamSimple(model, ctx).result();
		assert.equal(result.stopReason, "stop");
		assert.equal(provider.lastRoute, "fork");
		assert.deepEqual(opens, [
			{ kind: "resume", sessionId: "s1" },
			{ kind: "fork", sessionId: "s1", turnId: "t0" },
		]);
		provider.shutdown();
	});

	it("stops anchor recovery immediately when aborted", async () => {
		const file = join(mkdtempSync(join(tmpdir(), "pi-muse-prov-")), "a.jsonl");
		const registry = new AnchorRegistry(file);
		const messages: Message[] = [user("q0"), asst("a0"), user("q1"), asst("a1"), user("q2")];
		const ctx = normalizeContext({ systemPrompt: "S", tools: [tool], messages });
		const t = readTranscript(ctx);
		registry.put(t.chain[2], { sessionId: "s0", turnId: "t0", cwd: "/w" });
		registry.put(t.chain[4], { sessionId: "s1", turnId: "t1", cwd: "/w" });

		const ac = new AbortController();
		const opens: HostSpec["open"][] = [];
		const provider = new MuseSdkProvider({
			registry,
			cwd: () => "/w",
			async openSession(spec) {
				opens.push(spec.open);
				ac.abort();
				throw new Error("slow fork failed");
			},
		});

		const result = await provider.streamSimple(model, ctx, { signal: ac.signal }).result();
		assert.equal(result.stopReason, "aborted");
		assert.equal(opens.length, 1);
		provider.shutdown();
	});
});
