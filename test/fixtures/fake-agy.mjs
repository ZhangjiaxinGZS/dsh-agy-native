#!/usr/bin/env node
import { createHash, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { DatabaseSync } from 'node:sqlite';

function initFakeTrajectoryDb(sessionId) {
  const stateDir = process.env.AGY_STATE_DIR?.trim();
  if (!stateDir) return;
  const convDir = path.join(stateDir, 'conversations');
  fs.mkdirSync(convDir, { recursive: true });
  const dbPath = path.join(convDir, `${sessionId}.db`);
  const db = new DatabaseSync(dbPath);
  try {
    db.exec(`
      CREATE TABLE IF NOT EXISTS trajectory_meta (
        trajectory_id text PRIMARY KEY,
        cascade_id text,
        trajectory_type integer,
        source integer
      );
      CREATE TABLE IF NOT EXISTS steps (
        idx integer PRIMARY KEY,
        step_type integer NOT NULL DEFAULT 0,
        status integer NOT NULL DEFAULT 0,
        has_subtrajectory numeric NOT NULL DEFAULT false,
        metadata blob,
        error_details blob,
        permissions blob,
        task_details blob,
        render_info blob,
        step_payload blob,
        step_format integer NOT NULL DEFAULT 0
      );
    `);
    db.prepare(
      'INSERT OR REPLACE INTO trajectory_meta (trajectory_id, cascade_id, trajectory_type, source) VALUES (?, ?, 4, 17)',
    ).run(randomUUID(), sessionId);
  } finally {
    db.close();
  }
}

function readFakeTrajectoryDbSteps(sessionId) {
  const stateDir = process.env.AGY_STATE_DIR?.trim();
  if (!stateDir) return undefined;
  const dbPath = path.join(stateDir, 'conversations', `${sessionId}.db`);
  if (!fs.existsSync(dbPath)) return undefined;
  const db = new DatabaseSync(dbPath);
  try {
    return db.prepare('SELECT idx, step_type, status, step_payload FROM steps ORDER BY idx ASC').all();
  } finally {
    db.close();
  }
}

function appendFakeDbStep(sessionId, stepType, status, payloadBuf) {
  const stateDir = process.env.AGY_STATE_DIR?.trim();
  if (!stateDir) return;
  const dbPath = path.join(stateDir, 'conversations', `${sessionId}.db`);
  if (!fs.existsSync(dbPath)) return;
  const db = new DatabaseSync(dbPath);
  try {
    db.exec('PRAGMA busy_timeout = 3000;');
    const row = db.prepare('SELECT COALESCE(MAX(idx), -1) + 1 AS nextIdx FROM steps').get();
    const nextIdx = row.nextIdx;
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload, step_format) VALUES (?, ?, ?, 0, ?, 0)',
    ).run(nextIdx, stepType, status, payloadBuf ?? Buffer.alloc(0));
  } catch {
    // Ignore schema mismatch in FAKE_AGY_CORRUPT_SCHEMA test mode
  } finally {
    db.close();
  }
}

function fakeToolCallPlannerPayload() {
  // Minimal valid protobuf: field 20 (bytes) -> field 7 (bytes) = "tc"
  const inner = Buffer.from([0x3a, 0x02, 0x74, 0x63]);
  return Buffer.concat([Buffer.from([0xa2, 0x01, inner.length]), inner]);
}

function fakeTextPlannerPayload(text) {
  const txt = Buffer.from(text, 'utf8');
  const inner = Buffer.concat([Buffer.from([0x0a, txt.length]), txt]);
  return Buffer.concat([Buffer.from([0xa2, 0x01, inner.length]), inner]);
}

if (process.argv.includes('--help')) {
  console.log('  --process-per-session  Isolate session workers');
  process.exit(0);
}

const rl = createInterface({ input: process.stdin });
const sessions = new Map();
const createdInThisProcess = new Set();
let sessionCounter = 0;

function send(obj) {
  process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...obj }) + '\n');
}

async function callMcp(mcpServer, method, params, signal) {
  const headers = { 'content-type': 'application/json' };
  for (const h of mcpServer.headers ?? []) {
    headers[h.name] = h.value;
  }
  const resp = await fetch(mcpServer.url, {
    method: 'POST',
    headers,
    body: JSON.stringify({ jsonrpc: '2.0', id: Math.floor(Math.random() * 1e6), method, params }),
    ...(signal ? { signal } : {}),
  });
  return resp.json();
}

const permissions = new Map();
let permissionSeq = 0;
function permission(sessionId, name) {
  const id = `perm-${++permissionSeq}`;
  return new Promise(resolve => {
    permissions.set(id, resolve);
    send({ id, method: 'session/request_permission', params: {
      sessionId, toolCall: { name },
      options: ['allow_once', 'reject_once'].map(kind => ({ kind, optionId: kind })),
    } });
  });
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (permissions.has(msg.id)) {
    permissions.get(msg.id)(msg.result.outcome.optionId);
    permissions.delete(msg.id);
    return;
  }
  if (msg.method === 'initialize') {
    send({
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true },
          sessionCapabilities: { load: {}, close: {} },
          _meta: { antigravity: { tier: true, systemPrompt: { append: true } } },
        },
      },
    });
    return;
  }

  if (msg.method?.startsWith('session/') && fs.existsSync('catalog.json')) {
    fs.appendFileSync('rpc.log', `${msg.method}:${msg.params?.modelId ?? ''}\n`);
  }
  if (msg.method === 'session/new') {
    const meta = msg.params?._meta?.antigravity ?? {};
    if (msg.params.mcpServers?.length && !process.argv.includes('--process-per-session')) {
      send({ id: msg.id, error: { code: -32602, message: 'Missing per-session HTTP MCP worker' } });
      return;
    }
    if (meta.excludeDefaultComponents === true) {
      send({
        id: msg.id,
        error: { code: -32001, message: 'TOS violation hazard: excludeDefaultComponents must not be true' },
      });
      return;
    }
    if (meta.systemPrompt !== undefined) {
      send({
        id: msg.id,
        error: { code: -32002, message: 'WAF 429 hazard: systemPrompt must never mutate official systemInstruction' },
      });
      return;
    }
    const sessionId = `fake-sess-${process.pid}-${++sessionCounter}`;
    createdInThisProcess.add(sessionId);
    initFakeTrajectoryDb(sessionId);
    if (process.env.FAKE_AGY_CORRUPT_SCHEMA === '1') {
      const stateDir = process.env.AGY_STATE_DIR?.trim();
      if (stateDir) {
        const dbPath = path.join(stateDir, 'conversations', `${sessionId}.db`);
        const db = new DatabaseSync(dbPath);
        try {
          db.exec('DROP TABLE IF EXISTS steps; CREATE TABLE IF NOT EXISTS steps_v2 (id integer PRIMARY KEY);');
        } finally {
          db.close();
        }
      }
    }
    const slowNewMs = Number(process.env.FAKE_AGY_SLOW_NEW_MS ?? 0);
    if (slowNewMs > 0) {
      await new Promise((r) => setTimeout(r, slowNewMs));
    }
    sessions.set(sessionId, {
      mcpServer: msg.params?.mcpServers?.[0],
      modelId: 'gemini-4-carbon-medium',
      prompts: 0,
      dbSteps: [],
    });
    send({
      id: msg.id,
      result: {
        sessionId,
        models: {
          currentModelId: 'gemini-4-carbon-medium',
          availableModels: fs.existsSync('catalog.json') ? JSON.parse(fs.readFileSync('catalog.json', 'utf8')) : [
            { modelId: 'gemini-4-carbon-medium', name: 'Gemini 4 Carbon (Medium)' },
            { modelId: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)' },
            { modelId: 'gemini-4-hydrogen-xhigh', name: 'Gemini 4 Hydrogen (XHigh)' },
            { modelId: 'gemini-4-hydrogen-high', name: 'Gemini 4 Hydrogen (High)' },
          ],
        },
        _meta: {
          antigravity: {
            tier: { name: 'Google AI Ultra', id: 'ultra-tier' },
          },
        },
      },
    });
    return;
  }

  if (msg.method === 'session/load') {
    const sessionId = msg.params.sessionId;
    // The crash scenario saves one pre-crash session; newly created sessions in this process can always load.
    if (
      fs.existsSync('saved-session') &&
      !createdInThisProcess.has(sessionId) &&
      fs.readFileSync('saved-session', 'utf8') !== sessionId
    ) {
      send({ id: msg.id, error: { code: -32000, message: 'No saved session' } });
      return;
    }
    const existing = sessions.get(sessionId);
    const loadedDbSteps = readFakeTrajectoryDbSteps(sessionId) ?? existing?.dbSteps ?? [];
    if (process.env.FAKE_AGY_FAIL_HYDRATED_LOAD === '1' && loadedDbSteps.length > 0) {
      send({
        id: msg.id,
        error: { code: -32099, message: 'Incompatible trajectory schema (simulated agy upgrade)' },
      });
      return;
    }
    sessions.set(sessionId, {
      mcpServer: msg.params?.mcpServers?.[0] ?? existing?.mcpServer,
      modelId: existing?.modelId ?? 'gemini-4-carbon-medium',
      prompts: existing?.prompts ?? 1,
      dbSteps: loadedDbSteps,
    });
    send({ method: 'session/update', params: { sessionId, update: {
      sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'historical load event' },
    } } });
    send({ id: msg.id, result: {} });
    return;
  }

  if (msg.method === 'session/set_model') {
    const sess = sessions.get(msg.params.sessionId);
    if (sess) sess.modelId = msg.params.modelId;
    send({ id: msg.id, result: {} });
    return;
  }

  if (msg.method === 'session/cancel') {
    const sess = sessions.get(msg.params.sessionId);
    if (sess) sess.cancelled = true;
    return;
  }

  if (msg.method === 'session/close') {
    sessions.delete(msg.params.sessionId);
    send({ id: msg.id, result: {} });
    return;
  }

  if (msg.method === 'session/prompt') {
    const { sessionId, prompt } = msg.params;
    const sess = sessions.get(sessionId);
    sess.cancelled = false;
    sess.prompts += 1;

    const textJoined = prompt
      .filter((p) => p.type === 'text')
      .map((p) => p.text)
      .join('\n');
    const imagePart = prompt.find((p) => p.type === 'image');

    if (!textJoined.includes('CALL_SPARSE_USAGE_LOOP')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 512, size: 1048576 },
        },
      });

      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_thought_chunk',
            content: { type: 'text', text: 'Thinking step...' },
          },
        },
      });
    }

    if (textJoined.includes('SET_HIGH_BASELINE')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 40_000, size: 1_048_576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `HighBaseline Session=${sessionId} Turn=${sess.prompts}` },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 40_000,
            outputTokens: 30,
            cachedReadTokens: 0,
            totalTokens: 40_030,
          },
        },
      });
      return;
    }

    if (textJoined.includes('CALL_TOOL_AFTER_CHECKPOINT') && sess.mcpServer) {
      // Simulate silent AGY CHECKPOINT (40k -> 10k) happening BEFORE an MCP tool call!
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 10_000, size: 1_048_576 },
        },
      });
      const r1 = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'AFTER_CP' },
      });
      if (sess.cancelled) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      const out = r1?.result?.content?.[0]?.text ?? '';
      if (out === 'SLOW_AFTER_CP') {
        await new Promise((r) => setTimeout(r, 120));
        if (sess.cancelled) {
          send({ id: msg.id, result: { stopReason: 'cancelled' } });
          return;
        }
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 10_500, size: 1_048_576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `ToolAfterCheckpoint=${out}` } },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: { inputTokens: 10_500, outputTokens: 20, cachedReadTokens: 0, totalTokens: 10_520 },
        },
      });
      return;
    }

    if (textJoined.includes('SLOW_COMPACTION_FOR_ABORT')) {
      await new Promise((r) => setTimeout(r, 400));
      if (sess.cancelled) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Slow compaction done' } },
        },
      });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('TRIGGER_AGY_CHECKPOINT')) {
      // Simulate agy silently running an internal CHECKPOINT that shrinks prompt from 40k -> 10k.
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 10_000, size: 1_048_576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `AfterSilentCheckpoint Session=${sessionId} Turn=${sess.prompts}` },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 10_000,
            outputTokens: 25,
            cachedReadTokens: 0,
            totalTokens: 10_025,
          },
        },
      });
      return;
    }

    if (textJoined.includes('INSPECT_DB_TRAJECTORY')) {
      const types = (sess.dbSteps ?? []).map((r) => r.step_type).join(',');
      const mcpToolsList = sess.mcpServer
        ? (await callMcp(sess.mcpServer, 'tools/list', {})).result.tools.map((t) => t.name).join(',')
        : '';
      const out = JSON.stringify({
        sessionId,
        dbStepTypes: types,
        dbStepCount: (sess.dbSteps ?? []).length,
        hasHistoryTagInPrompt: textJoined.includes('<conversation_history>'),
        promptBytes: Buffer.byteLength(textJoined, 'utf8'),
        mcpTools: mcpToolsList,
        promptText: textJoined,
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: out } },
        },
      });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('INSPECT_CURRENT_INPUT')) {
      const current = textJoined.split('<current_input>').at(-1);
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: current },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }
    if (textJoined.includes('SAVE_FOR_LOAD') && !fs.existsSync('saved-session')) fs.writeFileSync('saved-session', sessionId);
    if (textJoined.includes('EXIT_FIXTURE_PROCESS')) process.exit(24);
    const member = /CALL_PTC_MEMBER_(\d+)/.exec(textJoined)?.[1];
    if (member !== undefined) {
      const [own, foreign, unknown] = await Promise.all([
        permission(sessionId, `mcp_dsh_member_${member}`),
        permission(sessionId, `mcp_dsh_member_${Number(member) + 1}`),
        permission('missing-session', 'mcp_dsh_run_code'),
      ]);
      const route = createHash('sha256').update(sess.mcpServer.url).digest('hex').slice(0, 16);
      const reply = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'run_code', arguments: { member, route, pid: process.pid, own, foreign, unknown },
      });
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: `member=${member} result=${reply.result.content[0].text} active=${sessions.size}` },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('WAIT_UNTIL_CANCELLED')) {
      // Simulate real agy writing a USER_INPUT step and a CANCELED (status=6) step when aborted
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      for (let i = 0; i < 40 && !sess.cancelled; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      appendFakeDbStep(sessionId, 15, 6, fakeTextPlannerPayload('aborted'));
      send({ id: msg.id, result: { stopReason: 'cancelled' } });
      return;
    }

    if (textJoined.includes('CALL_TOOL_THEN_ABORT') && sess.mcpServer) {
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      appendFakeDbStep(sessionId, 15, 3, fakeToolCallPlannerPayload());
      const r1 = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'turn18-step6' },
      });
      if (sess.cancelled || r1?.error || !r1?.result) {
        appendFakeDbStep(sessionId, 132, 6, Buffer.from('canceled', 'utf8'));
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      // Step 6 succeeded in agy DB (status=3 DONE)
      appendFakeDbStep(sessionId, 132, 3, Buffer.from(r1.result.content[0].text, 'utf8'));
      // Step 7 starts tool calls and holds until user aborts -> writes orphaned tool planner + status=6 MCP_TOOL
      appendFakeDbStep(sessionId, 15, 3, fakeToolCallPlannerPayload());
      for (let i = 0; i < 40 && !sess.cancelled; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      appendFakeDbStep(sessionId, 132, 6, Buffer.from('canceled-step7', 'utf8'));
      send({ id: msg.id, result: { stopReason: 'cancelled' } });
      return;
    }

    if (textJoined.includes('ALWAYS_WHITESPACE_FINAL') || sess.alwaysWhitespace) {
      sess.alwaysWhitespace = true;
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: '\n' } },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 100,
            outputTokens: 20,
            cachedReadTokens: 1000,
            cachedWriteTokens: 0,
            thoughtTokens: 15,
            totalTokens: 1120,
          },
        },
      });
      return;
    }

    if (
      textJoined.includes('Your previous response contained no visible text output') &&
      sess.pendingEmptyRecovery
    ) {
      const recovered = sess.pendingEmptyRecovery;
      sess.pendingEmptyRecovery = undefined;
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `${recovered}:Turn=${sess.prompts}:Session=${sessionId}` },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 500,
            outputTokens: 300,
            cachedReadTokens: 144_500,
            cachedWriteTokens: 0,
            thoughtTokens: 100,
            totalTokens: 145_300,
          },
        },
      });
      return;
    }

    if (
      textJoined.includes('CALL_TOOL_THEN_WHITESPACE_FINAL') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      const r1 = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'step-1' },
      });
      if (sess.cancelled || r1?.error || !r1?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      // Simulate Turn 17 bug: stream interrupted notice + reasoning + "\n" only + end_turn!
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '\n⚠ The stream was interrupted. Please continue the task you were working on.\n',
            },
          },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_thought_chunk',
            content: { type: 'text', text: 'Synthesized all tool outputs.' },
          },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: '\n' },
          },
        },
      });
      sess.pendingEmptyRecovery = `Recovered(${r1.result.content[0].text})`;
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 10_000,
            outputTokens: 4_236,
            cachedReadTokens: 144_516,
            cachedWriteTokens: 0,
            thoughtTokens: 3_322,
            totalTokens: 158_752,
          },
        },
      });
      return;
    }

    if (textJoined.includes('SIMULATE_UPSTREAM_429')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n',
            },
          },
        },
      });
      await new Promise((r) => setTimeout(r, 80));
      if (!sess.cancelled) {
        send({
          method: 'session/update',
          params: {
            sessionId,
            update: {
              sessionUpdate: 'agent_message_chunk',
              content: {
                type: 'text',
                text: '\n⚠ API error (attempt 2): SHOULD_NEVER_REACH_ATTEMPT_2\n',
              },
            },
          },
        });
      }
      send({ id: msg.id, result: { stopReason: sess.cancelled ? 'cancelled' : 'end_turn' } });
      return;
    }

    if (textJoined.includes('CALL_FALLBACK_PARALLEL_TOOLS') && sess.mcpServer) {
      const [r1, r2] = await Promise.all([
        callMcp(sess.mcpServer, 'tools/call', { name: 'get_left', arguments: { q: 'L' } }),
        callMcp(sess.mcpServer, 'tools/call', { name: 'get_right', arguments: { q: 'R' } }),
      ]);
      const t1 = r1?.result?.content?.[0]?.text ?? '';
      const t2 = r2?.result?.content?.[0]?.text ?? '';
      const imgTag = imagePart ? ` Img=${Buffer.from(imagePart.data, 'base64').toString('utf8')}` : '';
      const quotedTag = textJoined.includes('`/compact`') ? ' QuotedSlash=ok' : '';
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `Combined=${t1}+${t2}${imgTag}${quotedTag}` } },
        },
      });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (
      textJoined.includes('CALL_PARALLEL_TOOLS') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      // Fire 2 concurrent MCP tools/call requests within 5ms!
      const [r1, r2] = await Promise.all([
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: 'L', toolSummary: 'left' },
        }),
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_right',
          arguments: { q: 'R', toolSummary: 'right' },
        }),
      ]);
      if (sess.cancelled || r1?.error || r2?.error || !r1?.result || !r2?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      const combined = `${r1.result.content[0].text}+${r2.result.content[0].text}`;
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 938, size: 1048576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `Combined=${combined}` },
          },
        },
      });
    } else if (
      textJoined.includes('CALL_STRAGGLER_TOOLS') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      // Fire call 1 at 0ms and call 2 at 55ms (crossing the 20ms batchWindowMs boundary)
      const p1 = callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'FIRST' },
      });
      const p2 = new Promise((r) => setTimeout(r, 55)).then(() =>
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_right',
          arguments: { q: 'LATE' },
        }),
      );
      const [r1, r2] = await Promise.all([p1, p2]);
      if (sess.cancelled || r1?.error || r2?.error || !r1?.result || !r2?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      const c2Summary = r2.result.content
        .map((item) => (item.type === 'image' ? `[mcp-img:${item.mimeType}:${item.data.length}]` : item.text))
        .join('|BLOCK|');
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: `Straggler=${sessionId}:T${sess.prompts}:${r1.result.content[0].text}+${c2Summary}`,
            },
          },
        },
      });
    } else if (textJoined.includes('CALL_SIX_STEP_LOOP') && sess.mcpServer) {
      // Simulate 5 sequential tool steps (~180k context each) + final step 6 (cumulative > 1M window!)
      for (let i = 1; i <= 5; i++) {
        send({
          method: 'session/update',
          params: {
            sessionId,
            update: { sessionUpdate: 'usage_update', used: 180_000 + i * 2_000, size: 1048576 },
          },
        });
        const r = await callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: `step-${i}` },
        });
        if (sess.cancelled || r?.error || !r?.result) {
          send({ id: msg.id, result: { stopReason: 'cancelled' } });
          return;
        }
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 192_000, size: 1048576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Six-step loop complete' },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 19_200,
            outputTokens: 3_600,
            cachedReadTokens: 1_099_200,
            cachedWriteTokens: 0,
            thoughtTokens: 1_200,
            totalTokens: 1_122_000,
          },
        },
      });
      return;
    } else if (textJoined.includes('CALL_TOOL_THEN_DROP_MCP') && sess.mcpServer) {
      // Simulate agy's MCP HTTP client timing out and closing the TCP socket while DSH is still executing a long tool.
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      appendFakeDbStep(sessionId, 15, 3, fakeToolCallPlannerPayload());
      const ac = new AbortController();
      const dropTimer = setTimeout(() => ac.abort(new Error('Simulated MCP HTTP timeout')), 45);
      try {
        await callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: 'long-build' },
        }, ac.signal);
      } catch {
        // Expected: HTTP socket closed before DSH finished executing the tool
      } finally {
        clearTimeout(dropTimer);
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Tool timed out in agy' },
          },
        },
      });
    } else if (textJoined.includes('SIMULATE_UNAUTHENTICATED')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '⚠ API error (attempt 1): UNAUTHENTICATED (code 401): Token expired',
            },
          },
        },
      });
      return;
    } else if (textJoined.includes('SIMULATE_429_QUOTA')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Quota exceeded',
            },
          },
        },
      });
      return;
    } else if (textJoined.includes('SLOW_STREAM_TEXT')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `SlowStart=${process.pid}:` },
          },
        },
      });
      await new Promise((r) => setTimeout(r, 220));
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `SlowDone=${sessionId}` },
          },
        },
      });
    } else if (textJoined.includes('CALL_SLOW_TOOL_FOR_DRAIN') && sess.mcpServer) {
      const r = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'drain-tool' },
      });
      const text = r?.result?.content?.map((c) => c.text).join('') ?? 'MISSING';
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `DrainToolPid=${process.pid} Result=${text}` },
          },
        },
      });
    } else if (textJoined.includes('CALL_SPARSE_USAGE_LOOP') && sess.mcpServer) {
      // Simulate 3 tool steps where `agy` omits intermediate `usage_update` frames completely!
      for (let i = 1; i <= 3; i++) {
        send({
          method: 'session/update',
          params: {
            sessionId,
            update: {
              sessionUpdate: 'agent_thought_chunk',
              content: { type: 'text', text: `Sparse thinking ${i}...` },
            },
          },
        });
        const r = await callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: `sparse-${i}` },
        });
        if (sess.cancelled || r?.error || !r?.result) {
          send({ id: msg.id, result: { stopReason: 'cancelled' } });
          return;
        }
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 8_800, size: 1048576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Sparse loop complete' },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 8_200,
            outputTokens: 450,
            cachedReadTokens: 16_500,
            cachedWriteTokens: 0,
            thoughtTokens: 200,
            totalTokens: 25_150,
          },
        },
      });
      return;
    } else {
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      const imgTag = imagePart ? ` [img:${imagePart.mimeType}:${imagePart.data.length}]` : '';
      const dbText = (sess.dbSteps ?? [])
        .map((r) => (r.step_payload ? Buffer.from(r.step_payload).toString('utf8') : ''))
        .join('\n');
      const echoTag =
        textJoined.includes('ECHO_PROMPT') || dbText.includes('ECHO_PROMPT')
          ? ` Prompt=${JSON.stringify(textJoined)}${dbText ? ` DbText=${JSON.stringify(dbText)}` : ''}`
          : '';
      const replyText = `Session=${sessionId} Turn=${sess.prompts} Model=${sess.modelId}${imgTag}${echoTag}`;
      appendFakeDbStep(sessionId, 15, 3, fakeTextPlannerPayload('ok'));
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: replyText,
            },
          },
        },
      });
    }

    send({
      id: msg.id,
      result: {
        stopReason: 'end_turn',
        usage: {
          inputTokens: 1000,
          outputTokens: 50,
          cachedReadTokens: 400,
          cachedWriteTokens: 0,
          thoughtTokens: 15,
          totalTokens: 1450,
        },
      },
    });
  }
});
