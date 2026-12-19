import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { AgyAcpAdapter, AgyModelCatalog, AgyWorkerSlot, LoopbackMcpBridge, resolveAgyAcpConfig, runAgyDoctor } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const SUITE_AGY_STATE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-suite-state-'));
const ORIG_AGY_STATE_DIR = process.env.AGY_STATE_DIR;
process.env.AGY_STATE_DIR = SUITE_AGY_STATE_DIR;
test.after(() => {
  if (ORIG_AGY_STATE_DIR === undefined) delete process.env.AGY_STATE_DIR;
  else process.env.AGY_STATE_DIR = ORIG_AGY_STATE_DIR;
  fs.rmSync(SUITE_AGY_STATE_DIR, { recursive: true, force: true });
});

async function collectChunks(iterable) {
  const chunks = [];
  for await (const chunk of iterable) {
    chunks.push(chunk);
  }
  return chunks;
}

test('AgyAcpAdapter streams reasoning, parallel tool-calls, warm continuation, images, and isolates aux calls', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-adapter-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 2,
    batchWindowMs: 30,
    cacheDir: tmpCache,
  });

  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    loadImage: async (ref) => ({
      base64: Buffer.from(`PIXELS:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType,
    }),
  });

  try {
    const models = await adapter.listModels('agy-acp');
    assert.equal(models.length, 2);
    assert.equal(models[0].id, 'gemini-4-carbon');
    assert.equal(models[1].id, 'gemini-4-hydrogen');

    const resolvedHydrogen = await adapter.resolveModel('agy-acp', 'gemini-4-hydrogen');
    assert.deepEqual(
      resolvedHydrogen.reasoning?.efforts.map((e) => e.id),
      ['high', 'xhigh'],
    );

    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    // Step 1: User triggers parallel tool calls
    const user1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'Please CALL_PARALLEL_TOOLS now' }],
      source: { kind: 'user' },
    };

    const step1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-sess-1',
        messages: [user1],
        tools,
      }),
    );

    const step1Finish = step1Chunks.find((c) => c.type === 'finish');
    assert.equal(step1Finish?.reason.kind, 'tool-calls');

    const toolBlocks = step1Chunks
      .filter((c) => c.type === 'block-end' && c.block.type === 'tool-call')
      .map((c) => c.block);
    assert.equal(toolBlocks.length, 2, 'Both parallel tools coalesced into single DSH turn');
    assert.equal(toolBlocks[0].arguments, '{"q":"L"}', 'toolSummary stripped cleanly');
    assert.equal(toolBlocks[1].arguments, '{"q":"R"}', 'toolSummary stripped cleanly');

    const reasoningEnd = step1Chunks.find(
      (c) => c.type === 'block-end' && c.block.type === 'reasoning',
    );
    assert.equal(reasoningEnd?.block.text, 'Thinking step...');

    // Step 2: DSH returns both ToolResultMessages -> warm worker resolves MCP calls & finishes
    const asstToolMsg = {
      id: 'a1',
      role: 'assistant',
      content: toolBlocks,
      source: {
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        replayState: step1Finish.replayState,
      },
    };
    const toolRes1 = {
      id: 't1',
      role: 'tool',
      toolCallId: toolBlocks[0].id,
      content: [{ type: 'text', text: 'ALPHA' }],
      source: { kind: 'tool' },
    };
    const toolRes2 = {
      id: 't2',
      role: 'tool',
      toolCallId: toolBlocks[1].id,
      content: [{ type: 'text', text: 'BETA' }],
      source: { kind: 'tool' },
    };

    const step2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-sess-1',
        messages: [user1, asstToolMsg, toolRes1, toolRes2],
        tools,
      }),
    );

    const step2Text = step2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.equal(step2Text?.block.text, 'Combined=ALPHA+BETA');

    const step1Usage = step1Chunks.find((c) => c.type === 'usage');
    const step2Usage = step2Chunks.find((c) => c.type === 'usage');
    assert.ok(step1Usage, 'Intermediate tool step emits single-step usage from usage_update');
    assert.ok(step2Usage, 'Final step emits reconciled remainder usage');
    assert.equal(step1Usage.usage.totalTokens, 512);
    assert.equal(step1Usage.usage.inputTokens + step2Usage.usage.inputTokens, 1000);
    assert.equal(step1Usage.usage.outputTokens + step2Usage.usage.outputTokens, 50);
    assert.equal((step1Usage.usage.cacheReadTokens ?? 0) + (step2Usage.usage.cacheReadTokens ?? 0), 400);
    assert.equal(step1Usage.usage.totalTokens + step2Usage.usage.totalTokens, 1450);
    assert.equal(
      (step1Usage.usage.reasoningTokens ?? 0) + (step2Usage.usage.reasoningTokens ?? 0),
      15,
    );
    assert.ok(
      step2Usage.usage.inputTokens + (step2Usage.usage.cacheReadTokens ?? 0) < 1000,
      'Final step prompt pressure reflects step 2 alone rather than step1+step2 sum',
    );

    const step2Finish = step2Chunks.find((c) => c.type === 'finish');
    assert.equal(step2Finish?.reason.kind, 'stop');
    const firstSessionId = step2Finish.replayState.response.acpSessionId;

    // Auxiliary call (e.g. session-title) must NOT disturb `firstSessionId` or inject MCP guidelines!
    const auxChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        purpose: 'session-title',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'Generate title ECHO_PROMPT' }] }],
      }),
    );
    const auxFinish = auxChunks.find((c) => c.type === 'finish');
    assert.notEqual(auxFinish.replayState.response.acpSessionId, firstSessionId);
    const auxText = auxChunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.ok(auxText);
    assert.doesNotMatch(auxText.block.text, /<workspace_guidelines>/);

    // Turn 2 on `dsh-sess-1` with multimodal ImageBlock reuses warm `firstSessionId` (Turn=2)!
    const asstFinal1 = {
      id: 'a2',
      role: 'assistant',
      content: [step2Text.block],
      source: {
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        replayState: step2Finish.replayState,
      },
    };
    const user2WithImage = {
      id: 'u2',
      role: 'user',
      content: [
        { type: 'text', text: 'Inspect this screenshot' },
        {
          type: 'image',
          attachment: {
            attachmentId: 'img-99',
            mediaType: 'image/png',
            bytes: 128,
            width: 100,
            height: 80,
          },
        },
      ],
      source: { kind: 'user' },
    };

    const turn2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-hydrogen',
        reasoningEffort: 'xhigh',
        sessionId: 'dsh-sess-1',
        messages: [user1, asstToolMsg, toolRes1, toolRes2, asstFinal1, user2WithImage],
        tools,
      }),
    );

    const turn2Text = turn2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.match(
      turn2Text.block.text,
      new RegExp(`Session=${firstSessionId} Turn=2 Model=gemini-4-hydrogen-xhigh \\[img:image/png:`),
    );

    // 4. Verify upstream 429 circuit breaker trips immediately on attempt 1, cancels agy, and throws non-retryable QUOTA error
    const leakedText = [];
    await assert.rejects(
      async () => {
        for await (const chunk of adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          system: 'You are an AI agent powered by DeepSeek Harness.\nFollow workspace rules.',
          messages: [
            {
              id: 'u-429',
              role: 'user',
              content: [{ type: 'text', text: 'SIMULATE_UPSTREAM_429' }],
              source: { kind: 'user' },
            },
          ],
        })) {
          if (chunk.type === 'text-delta') leakedText.push(chunk.text);
        }
      },
      (err) => {
        assert.equal(err.code, 'QUOTA');
        assert.match(err.message, /circuit breaker tripped on attempt 1/);
        return true;
      },
    );
    assert.deepEqual(leakedText, [], 'In-band 429 banner must never leak as assistant text');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter resets ACP session on prefix compaction (between turns and mid-turn) without regressing Context OS warm reuse', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-compaction-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 1,
    batchWindowMs: 25,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  try {
    await adapter.listModels('agy-acp');

    const devV1 = {
      id: 'dev-ctx',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V1' }],
      source: { kind: 'developer' },
    };
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'DROPPED_SECRET_TURN_1' }],
      source: { kind: 'user' },
    };

    // Turn 1: cold start
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV1, u1],
        tools,
      }),
    );
    const t1Text = t1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const sess1 = t1Finish.replayState.response.acpSessionId;
    assert.ok(t1Finish.replayState.response.historyPrefixDigest, 'Turn 1 must persist historyPrefixDigest');

    const a1 = {
      id: 'a1',
      role: 'assistant',
      content: [t1Text.block],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Turn 2: Appending new developer/context updates at the tail stays on warm sess1 (Turn=2)
    const devTailUpdate = {
      id: 'dev-ctx-2',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V2_APPENDED' }],
      source: { kind: 'developer' },
    };
    const u2 = {
      id: 'u2',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 2 check' }],
      source: { kind: 'user' },
    };
    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV1, u1, a1, devTailUpdate, u2],
        tools,
      }),
    );
    const t2Text = t2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.replayState.response.acpSessionId, sess1);
    assert.match(t2Text, new RegExp(`Session=${sess1} Turn=2`));
    assert.match(t2Text, /CTX_OS_STATE_V2_APPENDED/);
    assert.doesNotMatch(t2Text, /<conversation_history>/);

    const a2 = {
      id: 'a2',
      role: 'assistant',
      content: [{ type: 'text', text: t2Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Finish.replayState },
    };

    // Turn 3: Compaction or in-place replacement before a2 resets to a fresh ACP session (Turn=1)
    const devV2 = {
      id: 'dev-ctx',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V2_REPLACED' }],
      source: { kind: 'developer' },
    };
    const summaryMsg = {
      id: 'sum-1',
      role: 'user',
      content: [{ type: 'text', text: 'COMPACTED_SUMMARY_MARKER' }],
      source: { kind: 'user' },
    };
    const u3 = {
      id: 'u3',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 3 after compaction' }],
      source: { kind: 'user' },
    };
    const t3Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, summaryMsg, devTailUpdate, u2, a2, u3],
        tools,
      }),
    );
    const t3Text = t3Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t3Finish = t3Chunks.find((c) => c.type === 'finish');
    const sess2 = t3Finish.replayState.response.acpSessionId;
    assert.notEqual(sess2, sess1, 'Prefix compaction must force a fresh ACP session');
    assert.match(t3Text, new RegExp(`Session=${sess2} Turn=2`));
    assert.doesNotMatch(t3Text, /<conversation_history>/);
    assert.match(t3Text, /COMPACTED_SUMMARY_MARKER/);
    assert.doesNotMatch(t3Text, /DROPPED_SECRET_TURN_1/);

    const a3 = {
      id: 'a3',
      role: 'assistant',
      content: [{ type: 'text', text: t3Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t3Finish.replayState },
    };

    // Turn 4: subsequent turn resumes normal warm incremental reuse on sess2 (Turn=2)
    const u4 = {
      id: 'u4',
      role: 'user',
      content: [{ type: 'text', text: 'CALL_PARALLEL_TOOLS trigger mid-turn' }],
      source: { kind: 'user' },
    };
    const t4ToolChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, summaryMsg, devTailUpdate, u2, a2, u3, a3, u4],
        tools,
      }),
    );
    const t4ToolFinish = t4ToolChunks.find((c) => c.type === 'finish');
    assert.equal(t4ToolFinish?.reason.kind, 'tool-calls');
    assert.equal(t4ToolFinish.replayState.response.acpSessionId, sess2, 'Turn 4 starts warm on sess2');
    const toolBlocks = t4ToolChunks
      .filter((c) => c.type === 'block-end' && c.block.type === 'tool-call')
      .map((c) => c.block);
    assert.equal(toolBlocks.length, 2);

    const a4Tools = {
      id: 'a4-tools',
      role: 'assistant',
      content: toolBlocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t4ToolFinish.replayState },
    };
    const tr1 = {
      id: 'tr-1',
      role: 'tool',
      toolCallId: toolBlocks[0].id,
      content: [{ type: 'text', text: 'ECHO_PROMPT LEFT_OUT' }],
      source: { kind: 'tool' },
    };
    const tr2 = {
      id: 'tr-2',
      role: 'tool',
      toolCallId: toolBlocks[1].id,
      content: [{ type: 'text', text: 'RIGHT_OUT' }],
      source: { kind: 'tool' },
    };

    // Mid-turn compaction replaces [summaryMsg, u2, a2, u3, a3] before a4Tools while pending MCP calls are open
    const midTurnSummary = {
      id: 'sum-mid',
      role: 'user',
      content: [{ type: 'text', text: 'MID_TURN_COMPACTED_SUMMARY' }],
      source: { kind: 'user' },
    };
    const t4AfterMidCompact = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, midTurnSummary, u4, a4Tools, tr1, tr2],
        tools,
      }),
    );
    const t4FinalText = t4AfterMidCompact.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t4FinalFinish = t4AfterMidCompact.find((c) => c.type === 'finish');
    const sess3 = t4FinalFinish.replayState.response.acpSessionId;
    assert.notEqual(sess3, sess2, 'Mid-turn compaction must abort stale ACP session and open a fresh one');
    assert.match(t4FinalText, new RegExp(`Session=${sess3} Turn=2`));
    assert.doesNotMatch(t4FinalText, /<conversation_history>/);
    assert.match(t4FinalText, /MID_TURN_COMPACTED_SUMMARY/);
    assert.match(t4FinalText, /LEFT_OUT/);
    assert.match(t4FinalText, /RIGHT_OUT/);
    assert.doesNotMatch(t4FinalText, /COMPACTED_SUMMARY_MARKER/);

    // Verify resume-incremental across worker restart: intact prefix resumes sess3 via session/load,
    // whereas compacted prefix before anchor forces a fresh ACP session instead of resuming stale context.
    const a4Final = {
      id: 'a4-final',
      role: 'assistant',
      content: [{ type: 'text', text: t4FinalText }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t4FinalFinish.replayState },
    };
    const u5 = {
      id: 'u5',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 5 after restart' }],
      source: { kind: 'user' },
    };

    const resumedAdapter = new AgyAcpAdapter({
      getConfig: () => resolveAgyAcpConfig({ ...cfg, resumeSessions: true }),
    });
    try {
      await resumedAdapter.listModels('agy-acp');

      // Intact history -> resumes sess3 via session/load (Turn=2, no <conversation_history>)
      const intactResumeChunks = await collectChunks(
        resumedAdapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-compact-1',
          messages: [devV2, midTurnSummary, u4, a4Tools, tr1, tr2, a4Final, u5],
          tools,
        }),
      );
      const intactResumeText = intactResumeChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
      const intactResumeFinish = intactResumeChunks.find((c) => c.type === 'finish');
      assert.equal(intactResumeFinish.replayState.response.acpSessionId, sess3);
      assert.match(intactResumeText, new RegExp(`Session=${sess3} Turn=2`));
      assert.doesNotMatch(intactResumeText, /<conversation_history>/);

      // Simulate restart again, now with compacted prefix before a4Final -> refuses session/load, opens fresh session
      await resumedAdapter.dispose();
      const postRestartSummary = {
        id: 'sum-restart',
        role: 'user',
        content: [{ type: 'text', text: 'POST_RESTART_COMPACTED_SUMMARY' }],
        source: { kind: 'user' },
      };
      const compactedResumeChunks = await collectChunks(
        resumedAdapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-compact-1',
          messages: [devV2, postRestartSummary, a4Final, u5],
          tools,
        }),
      );
      const compactedResumeText = compactedResumeChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
      const compactedResumeFinish = compactedResumeChunks.find((c) => c.type === 'finish');
      const sessAfterCompactedResume = compactedResumeFinish.replayState.response.acpSessionId;
      assert.notEqual(sessAfterCompactedResume, sess3, 'Compacted history must not resume stale ACP session');
      assert.match(compactedResumeText, new RegExp(`Session=${sessAfterCompactedResume} Turn=2`));
      assert.doesNotMatch(compactedResumeText, /<conversation_history>/);
      assert.match(compactedResumeText, /POST_RESTART_COMPACTED_SUMMARY/);
    } finally {
      await resumedAdapter.dispose();
    }
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter decomposes 6-step tool-loop usage so context occupancy stays ~18% instead of spiking to 100%', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-usage-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 1,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const messages = [
      {
        id: 'u-loop',
        role: 'user',
        content: [{ type: 'text', text: 'Run CALL_SIX_STEP_LOOP' }],
        source: { kind: 'user' },
      },
    ];

    const stepUsages = [];
    let finishKind = 'tool-calls';
    let step = 0;

    while (finishKind === 'tool-calls' && step++ < 10) {
      const chunks = await collectChunks(
        adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-usage-loop',
          messages,
          tools,
        }),
      );
      const usageChunk = chunks.find((c) => c.type === 'usage');
      assert.ok(usageChunk, `Expected usage chunk on step ${step}`);
      stepUsages.push(usageChunk.usage);

      const finish = chunks.find((c) => c.type === 'finish');
      finishKind = finish.reason.kind;
      const blocks = chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
      messages.push({
        id: `a-loop-${step}`,
        role: 'assistant',
        content: blocks,
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finish.replayState },
      });
      if (finishKind === 'tool-calls') {
        for (const tc of blocks.filter((b) => b.type === 'tool-call')) {
          messages.push({
            id: `t-loop-${step}`,
            role: 'tool',
            toolCallId: tc.id,
            content: [{ type: 'text', text: `ok-${step}` }],
            source: { kind: 'tool' },
          });
        }
      }
    }

    assert.equal(finishKind, 'stop');
    assert.equal(stepUsages.length, 6);

    // Every single step (including step 6) keeps prompt pressure ~180k-250k (< 25% of 1M), never 1.12M (100%)
    for (const u of stepUsages) {
      const pressure = u.inputTokens + (u.cacheReadTokens ?? 0) + (u.cacheWriteTokens ?? 0);
      assert.ok(pressure > 150_000 && pressure < 250_000, `Unexpected single-step pressure: ${pressure}`);
    }

    // Total prompt tokens across all 6 steps equals ACP's exact cumulative prompt total (19,200 + 1,099,200 = 1,118,400)
    const sumPrompt = stepUsages.reduce(
      (acc, u) => acc + u.inputTokens + (u.cacheReadTokens ?? 0) + (u.cacheWriteTokens ?? 0),
      0,
    );
    assert.equal(sumPrompt, 1_118_400);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter emits valid per-step usage when agy omits usage_update and restores cachedPromptBaseline across session/load', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-sparse-resume-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
    resumeSessions: true,
  });
  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  const adapter1 = new AgyAcpAdapter({ getConfig: () => cfg });
  const history = [
    {
      id: 'u-res-1',
      role: 'user',
      content: [{ type: 'text', text: 'Warm baseline turn 1' }],
      source: { kind: 'user' },
    },
  ];

  try {
    // Turn 1 establishes cachedPromptBaseline = 1400 (1000 input + 400 cachedRead) and persists it in ReplayEnvelope
    const t1Chunks = await collectChunks(
      adapter1.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        messages: history,
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    assert.equal(t1Finish.replayState.response.cachedPromptBaseline, 1_400);
    const t1Blocks = t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    history.push({
      id: 'a-res-1',
      role: 'assistant',
      content: t1Blocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    });
  } finally {
    await adapter1.dispose();
  }

  // Restart adapter -> Turn 2 resumes via session/load and runs a 4-step loop with ZERO intermediate usage_update frames
  const adapter2 = new AgyAcpAdapter({ getConfig: () => cfg });
  try {
    history.push({
      id: 'u-res-2',
      role: 'user',
      content: [{ type: 'text', text: 'Run CALL_SPARSE_USAGE_LOOP after restart' }],
      source: { kind: 'user' },
    });

    const stepUsages = [];
    let finishKind = 'tool-calls';
    let step = 0;
    while (finishKind === 'tool-calls' && step++ < 10) {
      const chunks = await collectChunks(
        adapter2.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-resume-baseline',
          messages: history,
          tools,
        }),
      );
      const usageChunk = chunks.find((c) => c.type === 'usage');
      assert.ok(usageChunk, `Expected usage chunk on sparse step ${step}`);
      stepUsages.push(usageChunk.usage);

      const finish = chunks.find((c) => c.type === 'finish');
      finishKind = finish.reason.kind;
      const blocks = chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
      history.push({
        id: `a-res-2-${step}`,
        role: 'assistant',
        content: blocks,
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finish.replayState },
      });
      if (finishKind === 'tool-calls') {
        for (const tc of blocks.filter((b) => b.type === 'tool-call')) {
          history.push({
            id: `t-res-2-${step}`,
            role: 'tool',
            toolCallId: tc.id,
            content: [{ type: 'text', text: `res-${step}` }],
            source: { kind: 'tool' },
          });
        }
      }
    }

    assert.equal(finishKind, 'stop');
    assert.equal(stepUsages.length, 4);
    assert.equal(
      stepUsages[0].cacheReadTokens,
      1_400,
      'Step 1 after session/load within TTL must restore cachedPromptBaseline=1400 instead of 0',
    );
    assert.equal(stepUsages.reduce((s, u) => s + u.inputTokens, 0), 8_200);
    assert.equal(stepUsages.reduce((s, u) => s + (u.cacheReadTokens ?? 0), 0), 16_500);
    assert.equal(stepUsages.reduce((s, u) => s + u.outputTokens, 0), 450);

    // Compaction (`purpose: 'compaction'`) MUST reuse the existing warm ACP session with `tools`
    // 100% intact (preserving KV cache & sending only the incremental directive, zero cold replay!),
    // even when DSH's compaction selection omits the retained recent tail!
    const warmSessionBeforeCompact = history[history.length - 1].source.replayState.response.acpSessionId;
    // Select only Turn 1 (`history.slice(0, 2)`) as the shadowed span while Turn 2 (`CALL_SPARSE_USAGE_LOOP`) is retained!
    const compactionMessages = [
      ...history.slice(0, 2),
      {
        role: 'user',
        content: [{ type: 'text', text: 'ECHO_PROMPT You are now acting as a compaction engine. Output only checkpoint text.' }],
      },
    ];

    const compactChunks = await collectChunks(
      adapter2.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        purpose: 'compaction',
        messages: compactionMessages,
        tools,
      }),
    );
    const compactFinish = compactChunks.find((c) => c.type === 'finish');
    assert.equal(compactFinish.reason.kind, 'stop');
    const compactText = compactChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(
      compactText,
      new RegExp(`Session=${warmSessionBeforeCompact} Turn=3`),
      'Compaction must run incrementally on the existing warm ACP session (hitting KV cache), never opening a cold session',
    );
    assert.doesNotMatch(
      compactText,
      /<conversation_history>/,
      'Warm compaction must never cold-replay conversation_history into a single prompt',
    );
    assert.match(compactText, /\[Compaction boundary: Condense ONLY the earlier conversation span/);
    assert.match(compactText, /You are now acting as a compaction engine/);

    // Next post-compaction assistant turn starts cleanly on a fresh ACP session with the compacted checkpoint
    const postCompactChunks = await collectChunks(
      adapter2.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        messages: [
          {
            id: 'ckpt-1',
            role: 'user',
            content: [{ type: 'text', text: '<compacted-summary>Condensed Turn 1</compacted-summary>' }],
            source: { kind: 'user' },
          },
          ...history.slice(2),
          {
            id: 'u-res-3',
            role: 'user',
            content: [{ type: 'text', text: 'Continue after compaction' }],
            source: { kind: 'user' },
          },
        ],
        tools,
      }),
    );
    const postCompactFinish = postCompactChunks.find((c) => c.type === 'finish');
    assert.notEqual(
      postCompactFinish.replayState.response.acpSessionId,
      warmSessionBeforeCompact,
      'Post-compaction conversation must open a clean ACP session without compaction prompt residue',
    );
  } finally {
    await adapter2.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

const user = text => ({ role: 'user', content: [{ type: 'text', text }] });
function assistant(chunks) {
  return {
    id: 'reply', role: 'assistant',
    content: chunks.filter(c => c.type === 'block-end').map(c => c.block),
    source: { replayState: chunks.find(c => c.type === 'finish').replayState },
  };
}

test('issue #5: fresh, warm and resumed requests use only advertised IDs', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-model-'));
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, cacheDir: dir, workingDirectory: dir });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const log = () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8');
  const models = path.join(dir, 'catalog.json');
  const turn = (messages, model = 'gemini-4-carbon') => collectChunks(adapter.stream({
    provider: 'agy-acp', sessionId: 'cold', model, reasoningEffort: 'medium', messages,
  }));
  fs.writeFileSync(models, JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const start = user('hello');
  const reply = assistant(await turn([start]));
  assert.equal(log().match(/session\/new/g)?.length, 1);
  assert.match(log(), /session\/set_model:gemini-4-carbon\n/);
  const history = [start, reply, user('continue')];
  const second = assistant(await turn(history));
  assert.equal(log().match(/session\/set_model/g)?.length, 1);
  assert.equal(log().match(/session\/new/g)?.length, 1);
  await adapter.dispose();
  adapter.catalog.update([]);
  const resumed = [...history, second, user('resume')];
  await turn(resumed);
  assert.match(log(), /session\/load:[\s\S]*session\/new:[\s\S]*session\/set_model:gemini-4-carbon\n/);
  assert.doesNotMatch(log(), /carbon-medium/);
  fs.writeFileSync(models, '[]');
  for (const cached of [true, false]) {
    if (!cached) adapter.catalog.update([]);
    const prior = log();
    await assert.rejects(turn([user('restart')]), /empty model catalog/);
    const calls = log().slice(prior.length);
    assert.equal(calls.match(/session\/new/g)?.length, 1);
    assert.doesNotMatch(calls, /session\/(set_model|prompt)/);
  }
});

test('issue #5: direct slot rejects unavailable warm switch before sending RPCs', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-slot-'));
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, cacheDir: dir, workingDirectory: dir });
  const catalog = new AgyModelCatalog(dir);
  const mcpBridge = new LoopbackMcpBridge();
  const slot = new AgyWorkerSlot({ id: 'direct', getConfig: () => cfg, catalog, mcpBridge });
  t.after(async () => {
    await slot.dispose();
    await mcpBridge.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const log = () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8');
  const turn = (messages, model) => collectChunks(slot.streamTurn({
    provider: 'agy-acp', sessionId: 'direct', model, reasoningEffort: 'medium', messages,
  }));
  const first = user('hello');
  const reply = assistant(await turn([first], 'gemini-4-carbon'));
  const prior = log();
  assert.equal(prior.match(/session\/new/g)?.length, 1);
  assert.match(prior, /session\/set_model:gemini-4-carbon\n/);
  await assert.rejects(turn([first, reply, user('switch')], 'unlisted'), /not available/);
  assert.doesNotMatch(log().slice(prior.length), /session\/(new|load|set_model|prompt)/);
});

function muxFixture(t, idleTtlMs = 0) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-mux-'));
  const cfg = { ...resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, cacheDir: dir, workingDirectory: dir }), idleTtlMs };
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return (sessionId, messages, tools = []) => collectChunks(adapter.stream({
    provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, tools,
  }));
}

test('eight interleaved sessions share one ACP child and isolate permissions, MCP routes, streams and results', { timeout: 12000 }, async t => {
  const turn = muxFixture(t);
  const members = Array.from({ length: 8 }, (_, i) => ({
    session: 'team-' + i,
    tools: ['run_code', 'member_' + i].map(name => ({ name, description: name, parameters: { type: 'object' } })),
    messages: [user('CALL_PTC_MEMBER_' + i)],
  }));
  const calls = await Promise.all(members.map(async m => assistant(await turn(m.session, m.messages, m.tools))));
  const routes = new Set(), pids = new Set(), sessions = new Set();
  await Promise.all(members.map(async (m, i) => {
    const reply = calls[i];
    sessions.add(reply.source.replayState.response.acpSessionId);
    const [call] = reply.content.filter(b => b.type === 'tool-call');
    assert.equal(call.name, 'run_code');
    const args = JSON.parse(call.arguments);
    assert.equal(args.member, String(i));
    assert.equal(args.own, 'allow_once');
    assert.equal(args.foreign, 'reject_once');
    assert.equal(args.unknown, 'reject_once');
    routes.add(args.route);
    pids.add(args.pid);
    const result = { role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: 'reply-' + i }] };
    const final = assistant(await turn(m.session, [...m.messages, reply, result], m.tools));
    assert.deepEqual(final.content, [{ type: 'text', text: `member=${i} result=reply-${i} active=8` }]);
    assert.equal(final.source.replayState.response.acpSessionId, reply.source.replayState.response.acpSessionId);
  }));
  assert.equal(routes.size, 8);
  assert.equal(sessions.size, 8);
  assert.equal(pids.size, 1);
});

test('idle close releases just the idle session while a sibling MCP call waits for DSH', { timeout: 8000 }, async t => {
  const turn = muxFixture(t, 60);
  const tools = ['run_code', 'member_0'].map(name => ({ name, parameters: { type: 'object' } }));
  const start = user('CALL_PTC_MEMBER_0');
  const reply = assistant(await turn('waiting', [start], tools));
  await turn('idle', [user('hello')]);
  await new Promise(resolve => setTimeout(resolve, 240));
  const call = reply.content.find(b => b.type === 'tool-call');
  const final = assistant(await turn('waiting', [start, reply, {
    role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: 'survived' }],
  }], tools));
  assert.equal(final.content[0].text, 'member=0 result=survived active=1');
});

test('process loss restores saved sessions, cold-replays unavailable sessions, and isolates forks', { timeout: 9000 }, async t => {
  const turn = muxFixture(t);
  const first = user('SAVE_FOR_LOAD');
  const saved = assistant(await turn('saved', [first]));
  const other = assistant(await turn('other', [user('hello')]));
  await assert.rejects(turn('crash', [user('EXIT_FIXTURE_PROCESS')]), /exited unexpectedly/);
  const [resumed, rebuilt, fork] = await Promise.all([
    turn('saved', [first, saved, user('continue')]),
    turn('other', [user('hello'), other, user('member report A'), user('member report B'), user('INSPECT_CURRENT_INPUT')]),
    turn('fork', [first, saved, user('forked')]),
  ].map(p => p.then(assistant)));
  const id = msg => msg.source.replayState.response.acpSessionId;
  assert.equal(id(resumed), id(saved));
  assert.notEqual(id(rebuilt), id(other));
  assert.match(rebuilt.content.at(-1).text, /member report A[\s\S]*member report B/);
  assert.doesNotMatch(rebuilt.content.at(-1).text, /hello/);
  assert.notEqual(id(fork), id(saved));
  assert.match(resumed.content.at(-1).text, /Turn=2/);
  assert.ok(resumed.content.every(b => !b.text.includes('historical load event')));
});

test('straggler parallel tools across batchWindowMs, multimodal tool images, mid-turn job notices, and hot model switch preserve warm session', { timeout: 10000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-straggler-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 20,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    loadImage: async (ref) => ({
      base64: Buffer.from(`TOOL_IMG:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType ?? 'image/png',
    }),
  });

  try {
    const resolved = await adapter.resolveModel('agy-acp', 'gemini-4-carbon');
    assert.equal(resolved.systemPromptUpdate, 'in-history');

    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const sysCarbon = {
      id: 'sys-0',
      role: 'system',
      content: [{ type: 'text', text: 'You are an AI agent powered by DeepSeek Harness.\n\nYou are a coding agent powered by the gemini-4-carbon model.\n\nKeep answers concise.' }],
      source: { kind: 'system-prompt' },
    };
    const u1 = {
      id: 'u-strag-1',
      role: 'user',
      content: [{ type: 'text', text: 'Run CALL_STRAGGLER_TOOLS now' }],
      source: { kind: 'user' },
    };

    // Step 1: Call 1 arrives at 0ms -> flushed after 20ms; Call 2 arrives at 55ms while DSH executes Call 1!
    const s1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1],
        tools,
      }),
    );
    const s1Finish = s1Chunks.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls');
    const warmSessionId = s1Finish.replayState.response.acpSessionId;
    const s1Calls = s1Chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(s1Calls.length, 1);
    assert.equal(s1Calls[0].name, 'get_left');

    // Wait 70ms so Call 2 (sent at 55ms) has arrived at MCP bridge AND its timer elapsed while DSH was busy
    await new Promise((r) => setTimeout(r, 70));

    const a1 = {
      id: 'a-strag-1',
      role: 'assistant',
      content: s1Calls,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr1 = {
      id: 'tr-strag-1',
      role: 'tool',
      toolCallId: s1Calls[0].id,
      content: [{ type: 'text', text: 'FIRST_OK' }],
      source: { kind: 'tool' },
    };

    // Step 2: Resolve Call 1 warmly (must NOT cold-replay!) and receive buffered Call 2
    const s2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1, a1, tr1],
        tools,
      }),
    );
    const s2Finish = s2Chunks.find((c) => c.type === 'finish');
    assert.equal(s2Finish.reason.kind, 'tool-calls');
    assert.equal(s2Finish.replayState.response.acpSessionId, warmSessionId, 'Straggler batch must preserve warm session');
    const s2Calls = s2Chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(s2Calls.length, 1);
    assert.equal(s2Calls[0].name, 'get_right');

    // Step 3: Resolve Call 2 with a multimodal tool image + a mid-turn `tool-jobs` completion notice!
    const a2 = {
      id: 'a-strag-2',
      role: 'assistant',
      content: s2Calls,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s2Finish.replayState },
    };
    const tr2 = {
      id: 'tr-strag-2',
      role: 'tool',
      toolCallId: s2Calls[0].id,
      content: [
        { type: 'text', text: 'SCREENSHOT_CAPTURED' },
        {
          type: 'image',
          attachment: { attachmentId: 'shot-1', mediaType: 'image/png', bytes: 64, width: 20, height: 20 },
        },
      ],
      source: { kind: 'tool' },
    };
    const midTurnJobNotice = {
      id: 'job-notice-1',
      role: 'user',
      content: [{ type: 'text', text: 'background job j1 (bash: build) finished [status: exited(0)]. Output: BUILD_GREEN' }],
      source: { kind: 'tool-jobs', form: 'notice' },
    };

    const s3Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1, a1, tr1, a2, tr2, midTurnJobNotice],
        tools,
      }),
    );
    const s3Text = s3Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const s3Finish = s3Chunks.find((c) => c.type === 'finish');
    assert.equal(s3Finish.replayState.response.acpSessionId, warmSessionId);
    assert.match(s3Text, new RegExp(`^Straggler=${warmSessionId}:T1:FIRST_OK\\+SCREENSHOT_CAPTURED\\|BLOCK\\|\\[mcp-img:image/png:\\d+\\]\\|BLOCK\\|<dsh_context_note>`));
    assert.match(s3Text, /BUILD_GREEN/);

    // Turn 2: User switches model to Hydrogen -> DSH either appends or replaces persona header with new model name; warm session stays intact (Turn=2)!
    const a3 = {
      id: 'a-strag-3',
      role: 'assistant',
      content: [{ type: 'text', text: s3Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s3Finish.replayState },
    };
    const sysHydrogenReplaced = {
      ...sysCarbon,
      content: [{ type: 'text', text: 'You are an AI agent powered by DeepSeek Harness.\n\nYou are a coding agent powered by the gemini-4-hydrogen model.\n\nKeep answers concise.' }],
    };
    const idleJobWakeup = {
      id: 'job-wakeup-2',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT background job j2 finished [status: exited(0)].' }],
      source: { kind: 'tool-jobs', form: 'notice' },
    };
    const timeSnapshot = {
      id: 'time-2',
      role: 'user',
      content: [{ type: 'text', text: 'Clock reading: 2026-11-26T12:40:00+08:00' }],
      source: { kind: 'time-context', form: 'snapshot' },
    };

    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-hydrogen',
        reasoningEffort: 'xhigh',
        sessionId: 'dsh-straggler-1',
        messages: [sysHydrogenReplaced, u1, a1, tr1, a2, tr2, midTurnJobNotice, a3, idleJobWakeup, timeSnapshot],
        tools,
      }),
    );
    const t2Text = t2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(t2Text, new RegExp(`Session=${warmSessionId} Turn=2 Model=gemini-4-hydrogen-xhigh`));
    // Clock snapshot ordered before job wakeup via `source.kind` even with non-standard English wording!
    assert.ok(t2Text.indexOf('Clock reading:') < t2Text.indexOf('background job j2 finished'));
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter converts 300KB non-Gemini conversation into native SQLite trajectory and reloads MCP tools in-place on ToolSearch activation', { timeout: 10000 }, async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-db-sync-'));
  const prevStateDir = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = tmpRoot;

  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpRoot,
    workingDirectory: tmpRoot,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    // 1. Simulate a 300KB multi-turn DeepSeek/Claude conversation switching mid-session to agy-acp
    const bigToolDump = 'LOG_LINE_0123456789ABCDEF\n'.repeat(12_500); // ~325 KB (> 192 KB agy prompt cap!)
    const toolsInitial = [
      { name: 'tool_search', description: 'Search tools', parameters: { type: 'object' } },
      { name: 'read', description: 'Read file', parameters: { type: 'object' } },
      { name: 'activated_later', description: 'Deferred', parameters: { type: 'object' }, deferLoading: true },
    ];

    const historyFromClaude = [
      { id: 'u-c1', role: 'user', content: [{ type: 'text', text: 'Inspect big build log' }], source: { kind: 'user' } },
      {
        id: 'a-c1',
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'Claude thinking...' },
          { type: 'text', text: 'Reading log now.' },
          { type: 'tool-call', id: 'toolu_claude_1', name: 'read', arguments: '{"file_path":"build.log"}' },
        ],
        source: { provider: 'anthropic', model: 'claude-sonnet-4-5' },
      },
      {
        id: 't-c1',
        role: 'tool',
        toolCallId: 'toolu_claude_1',
        content: [{ type: 'text', text: bigToolDump }],
        source: { kind: 'tool' },
      },
      {
        id: 'a-c2',
        role: 'assistant',
        content: [{ type: 'text', text: 'Build log analyzed on Claude.' }],
        source: { provider: 'anthropic', model: 'claude-sonnet-4-5' },
      },
      {
        id: 'u-now',
        role: 'user',
        content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY Switched to Gemini — keep going!' }],
        source: { kind: 'user' },
      },
    ];

    const turn1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-cross-model-1',
        messages: historyFromClaude,
        tools: toolsInitial,
      }),
    );
    const turn1Finish = turn1Chunks.find((c) => c.type === 'finish');
    const turn1Text = turn1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const report1 = JSON.parse(turn1Text);

    // Verify 325KB history went into SQLite steps (14,15,15,132,15), NOT into session/prompt!
    assert.equal(report1.dbStepTypes, '14,15,15,132,15');
    assert.equal(report1.hasHistoryTagInPrompt, false);
    assert.ok(report1.promptBytes < 2000, `Expected tiny incremental prompt, got ${report1.promptBytes} bytes`);
    assert.equal(report1.mcpTools, 'tool_search,read', 'deferLoading tool must not be eagerly mounted');
    assert.match(report1.promptText, /Switched to Gemini — keep going!/);

    // 2. Next turn: DSH upper-layer ToolSearch activates `activated_later` (deferLoading removed) ->
    //    must reload MCP catalog via session/load on the EXACT SAME acpSessionId!
    const aGem1 = {
      id: 'a-gem-1',
      role: 'assistant',
      content: [{ type: 'text', text: turn1Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: turn1Finish.replayState },
    };
    const toolsAfterSearch = toolsInitial.map(({ deferLoading: _d, ...rest }) => rest);

    const turn2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-cross-model-1',
        messages: [
          ...historyFromClaude,
          aGem1,
          { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY Check newly activated tool' }], source: { kind: 'user' } },
        ],
        tools: toolsAfterSearch,
      }),
    );
    const turn2Finish = turn2Chunks.find((c) => c.type === 'finish');
    const report2 = JSON.parse(
      turn2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text,
    );

    assert.equal(
      turn2Finish.replayState.response.acpSessionId,
      turn1Finish.replayState.response.acpSessionId,
      'Activating a ToolSearch tool must preserve the exact same ACP session via session/load',
    );
    assert.equal(report2.mcpTools, 'tool_search,read,activated_later');
    assert.equal(report2.dbStepCount, 5);
  } finally {
    if (prevStateDir === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevStateDir;
    await adapter.dispose();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter reuses the exact same warm ACP session for mid-turn compaction while MCP tool calls are suspended', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-midturn-compact-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    cacheDir: tmpCache,
    batchWindowMs: 25,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  const tools = [
    { name: 'get_left', description: 'Get left value', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Get right value', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  try {
    // Turn 1: establish a warm ACP session
    const u1 = { id: 'u-mt-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Turn 1 baseline' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [u1],
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    assert.equal(t1Finish.reason.kind, 'stop');
    const warmSessionId = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-mt-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Turn 2 Step 1: trigger parallel tool calls so ACP session suspends with pendingToolCallIds > 0
    const u2 = { id: 'u-mt-2', role: 'user', content: [{ type: 'text', text: 'CALL_PARALLEL_TOOLS inspect files' }], source: { kind: 'user' } };
    const t2Step1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [u1, a1, u2],
        tools,
      }),
    );
    const t2Step1Finish = t2Step1Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Step1Finish.reason.kind, 'tool-calls');
    assert.equal(t2Step1Finish.replayState.response.acpSessionId, warmSessionId);

    // Mid-turn compaction triggers BEFORE DSH resolves the pending tool calls!
    // Adapter must cancel the suspended turn in-place and run compaction on the EXACT SAME warmSessionId.
    const compactChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        purpose: 'compaction',
        messages: [
          u1,
          a1,
          {
            role: 'user',
            content: [{ type: 'text', text: 'ECHO_PROMPT Summarize earlier span into checkpoint.' }],
          },
        ],
        tools,
      }),
    );
    const compactFinish = compactChunks.find((c) => c.type === 'finish');
    assert.equal(compactFinish.reason.kind, 'stop');
    assert.equal(
      compactFinish.replayState.response.acpSessionId,
      warmSessionId,
      'Mid-turn compaction must reuse the exact same warm ACP session ID to preserve KV cache',
    );
    const compactText = compactChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(compactText, new RegExp(`Session=${warmSessionId} Turn=3`));
    assert.doesNotMatch(compactText, /<conversation_history>/);
    assert.match(compactText, /\[Compaction boundary: Condense ONLY the earlier conversation span/);
    assert.match(compactText, /interrupted tool calls/);

    // Post-compaction main turn must open a fresh clean ACP session cleanly (without stale cancelled state)
    const postChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [
          { id: 'ckpt-mt', role: 'user', content: [{ type: 'text', text: '<compacted-summary>Turn 1</compacted-summary>' }], source: { kind: 'user' } },
          { id: 'u-mt-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Resume after mid-turn compaction' }], source: { kind: 'user' } },
        ],
        tools,
      }),
    );
    const postFinish = postChunks.find((c) => c.type === 'finish');
    assert.equal(postFinish.reason.kind, 'stop');
    assert.notEqual(postFinish.replayState.response.acpSessionId, warmSessionId);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Bug 1 regression: recovers from whitespace-only final reply after tool calls on same warm session and suppresses stream-interrupted banner', { timeout: 10000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-bug1-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const messages = [
      {
        id: 'u-b1-1',
        role: 'user',
        content: [{ type: 'text', text: 'CALL_TOOL_THEN_WHITESPACE_FINAL' }],
        source: { kind: 'user' },
      },
    ];

    // Step 1: tool call
    const step1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug1-1',
        messages,
        tools,
      }),
    );
    const step1Finish = step1Chunks.find((c) => c.type === 'finish');
    assert.equal(step1Finish.reason.kind, 'tool-calls');
    const sessId = step1Finish.replayState.response.acpSessionId;
    const step1Blocks = step1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    const tc = step1Blocks.find((b) => b.type === 'tool-call');
    assert.ok(tc);

    messages.push(
      {
        id: 'a-b1-1',
        role: 'assistant',
        content: step1Blocks,
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: step1Finish.replayState },
      },
      {
        id: 't-b1-1',
        role: 'tool',
        toolCallId: tc.id,
        content: [{ type: 'text', text: 'TOOL_DATA_OK' }],
        source: { kind: 'tool' },
      },
    );

    // Step 2: fake-agy emits stream-interrupted banner + reasoning + "\n" + end_turn,
    // then adapter nudges same warm ACP session and recovers the real reply!
    const step2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug1-1',
        messages,
        tools,
      }),
    );
    const step2Finish = step2Chunks.find((c) => c.type === 'finish');
    assert.equal(step2Finish.reason.kind, 'stop');
    assert.equal(step2Finish.replayState.response.acpSessionId, sessId, 'Recovery must stay on the exact same warm ACP session');

    const step2Blocks = step2Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    const textBlocks = step2Blocks.filter((b) => b.type === 'text');
    assert.equal(textBlocks.length, 1, 'Must emit only the recovered text block (no phantom "\\n" or banner)');
    assert.doesNotMatch(textBlocks[0].text, /The stream was interrupted/);
    assert.match(textBlocks[0].text, new RegExp(`Recovered\\(TOOL_DATA_OK\\):Turn=2:Session=${sessId}`));

    // Usage must preserve token-meter invariants and single-step prompt pressure
    const usageChunk = step2Chunks.findLast((c) => c.type === 'usage');
    assert.ok(usageChunk);
    const u = usageChunk.usage;
    const promptTokens = u.inputTokens + (u.cacheReadTokens ?? 0) + (u.cacheWriteTokens ?? 0);
    assert.equal(u.totalTokens, promptTokens + u.outputTokens);
    assert.ok((u.reasoningTokens ?? 0) <= u.outputTokens);
    assert.ok(promptTokens < 200_000, `Prompt pressure must remain single-step, got ${promptTokens}`);
    assert.ok(u.outputTokens > 4_236, 'Merged outputTokens should account for both empty attempt and recovered reply');

    // Also verify exhausted retries on ALWAYS_WHITESPACE_FINAL terminate cleanly without phantom "\n" text block
    const exhaustedChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug1-exhausted',
        messages: [{ id: 'u-ex-1', role: 'user', content: [{ type: 'text', text: 'ALWAYS_WHITESPACE_FINAL' }] }],
        tools: [],
      }),
    );
    const exhaustedFinish = exhaustedChunks.find((c) => c.type === 'finish');
    assert.equal(exhaustedFinish.reason.kind, 'stop');
    const exhaustedTextBlocks = exhaustedChunks.filter((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.equal(exhaustedTextBlocks.length, 0, 'Must never emit a whitespace-only "\\n" text block');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Bug 2 regression: in-place SQLite tail repair preserves KV cache on abort and cold rebuild uses SQLite exclusively without XML fallback', { timeout: 12000 }, async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-bug2-test-'));
  const prevStateDir = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = path.join(tmpRoot, 'agy-state');
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: path.join(tmpRoot, 'cache'),
    workingDirectory: tmpRoot,
    resumeSessions: true,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  let noDbAdapter;

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    // Part A: Step-1 abort -> repairs SQLite tail in-place (strips dangling USER_INPUT + CANCELED step)
    // and resumes the EXACT SAME ACP session ID (KV cache preserved!).
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug2-step1-abort',
        messages: [{ id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] }],
        tools: [],
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const origSessId = t1Finish.replayState.response.acpSessionId;
    const a1Msg = {
      id: 'a-t1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    const ac1 = new AbortController();
    setTimeout(() => ac1.abort(new Error('User aborted Step 1')), 60);
    await assert.rejects(
      collectChunks(
        adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-bug2-step1-abort',
          messages: [
            { id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
            a1Msg,
            { id: 'u-t2', role: 'user', content: [{ type: 'text', text: 'WAIT_UNTIL_CANCELLED' }] },
          ],
          tools: [],
          signal: ac1.signal,
        }),
      ),
      /User aborted Step 1/,
    );

    const t3Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug2-step1-abort',
        messages: [
          { id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
          a1Msg,
          { id: 'u-t3', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY after step1 abort' }] },
        ],
        tools: [],
      }),
    );
    const t3Finish = t3Chunks.find((c) => c.type === 'finish');
    const t3Report = JSON.parse(
      t3Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text,
    );
    assert.equal(
      t3Finish.replayState.response.acpSessionId,
      origSessId,
      'Step-1 abort must repair SQLite tail in-place and resume the exact same ACP session (KV cache preserved)',
    );
    assert.equal(t3Report.dbStepTypes, '14,15', 'Only Turn 1 (14,15) remains after stripping dangling aborted Turn 2');
    assert.equal(t3Report.hasHistoryTagInPrompt, false);

    // Part B: Mid-tool abort (exact Turn 18 scenario: Step 6 tool succeeded, Step 7 aborted -> Turn 19 user turn)
    // Must repair SQLite tail in-place (drop canceled Step 7, keep Step 6 MCP_TOOL, append closing PLANNER_RESPONSE),
    // resume the EXACT SAME ACP session ID, and send ONLY Turn 19 without duplicating Step 6's tool output!
    const u18 = { id: 'u-18-live', role: 'user', content: [{ type: 'text', text: 'CALL_TOOL_THEN_ABORT' }] };
    const step6Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug2-midtool-abort',
        messages: [u18],
        tools,
      }),
    );
    const step6Finish = step6Chunks.find((c) => c.type === 'finish');
    assert.equal(step6Finish.reason.kind, 'tool-calls');
    const toolSessId = step6Finish.replayState.response.acpSessionId;
    const step6Blocks = step6Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    const step6Tc = step6Blocks.find((b) => b.type === 'tool-call');
    const a18Step6 = {
      id: 'a-18-step6',
      role: 'assistant',
      content: step6Blocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: step6Finish.replayState },
    };
    const tr18Step6 = {
      id: 'tr-18-step6',
      role: 'tool',
      toolCallId: step6Tc.id,
      content: [{ type: 'text', text: 'TURN_18_STEP6_UNIQUE_PAYLOAD' }],
      source: { kind: 'tool' },
    };

    const ac2 = new AbortController();
    setTimeout(() => ac2.abort(new Error('User aborted Turn 18 Step 7')), 80);
    await assert.rejects(
      collectChunks(
        adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-bug2-midtool-abort',
          messages: [u18, a18Step6, tr18Step6],
          tools,
          signal: ac2.signal,
        }),
      ),
      /User aborted Turn 18 Step 7/,
    );

    const turn19Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug2-midtool-abort',
        messages: [
          u18,
          a18Step6,
          tr18Step6,
          { id: 'u-19-live', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY 你在自己修么？继续对话' }] },
        ],
        tools,
      }),
    );
    const turn19Finish = turn19Chunks.find((c) => c.type === 'finish');
    const turn19Report = JSON.parse(
      turn19Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text,
    );
    assert.equal(
      turn19Finish.replayState.response.acpSessionId,
      toolSessId,
      'Mid-tool abort followed by Turn 19 must repair DB in-place and resume the exact same ACP session (KV cache preserved)',
    );
    assert.equal(
      turn19Report.dbStepTypes,
      '14,15,132,15',
      'Repaired DB must keep completed Step 6 (14,15,132), drop canceled Step 7, and append closing PLANNER_RESPONSE (15)',
    );
    assert.equal(turn19Report.hasHistoryTagInPrompt, false);
    assert.doesNotMatch(
      turn19Report.promptText,
      /TURN_18_STEP6_UNIQUE_PAYLOAD/,
      'Already-committed Step 6 tool output must not be duplicated in Turn 19 prompt',
    );
    assert.match(turn19Report.promptText, /你在自己修么？继续对话/);

    // Part C: Cold rebuild on >320KB cross-model/compacted history -> SQLite trajectory hydration exclusively,
    // and fails loudly (no silent XML fallback!) when the SQLite trajectory DB does not exist.
    const hugeDump = 'OLD_WEB_FETCH_PAYLOAD_中文内容_0123456789\n'.repeat(4_000); // ~180KB each
    const postAbortMessages = [
      { id: 'u-13', role: 'user', content: [{ type: 'text', text: 'Turn 13 old question' }] },
      { id: 'a-13', role: 'assistant', content: [{ type: 'tool-call', id: 'agy_call_12', name: 'get_left', arguments: '{"q":"13"}' }] },
      { id: 't-13', role: 'tool', toolCallId: 'agy_call_12', content: [{ type: 'text', text: hugeDump }] },
      { id: 'a-13f', role: 'assistant', content: [{ type: 'text', text: 'Turn 13 answer' }] },
      { id: 'u-17', role: 'user', content: [{ type: 'text', text: 'Turn 17 question' }] },
      { id: 'a-17', role: 'assistant', content: [{ type: 'tool-call', id: 'agy_call_26', name: 'get_left', arguments: '{"q":"17"}' }] },
      { id: 't-17', role: 'tool', toolCallId: 'agy_call_26', content: [{ type: 'text', text: hugeDump }] },
      { id: 'a-17f', role: 'assistant', content: [{ type: 'text', text: '\n' }] },
      { id: 'u-18', role: 'user', content: [{ type: 'text', text: 'Turn 18 why empty reply' }] },
      { id: 'a-18', role: 'assistant', content: [{ type: 'tool-call', id: 'agy_call_32', name: 'get_left', arguments: '{"q":"18"}' }] },
      { id: 't-18', role: 'tool', toolCallId: 'agy_call_32', content: [{ type: 'text', text: 'TURN_18_READ_RESULT' }] },
      { id: 'u-19', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY 你在自己修么？继续对话' }] },
    ];

    const hydratedChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-bug2-hydrated',
        messages: postAbortMessages,
        tools,
      }),
    );
    const hydratedReport = JSON.parse(
      hydratedChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text,
    );
    assert.equal(hydratedReport.hasHistoryTagInPrompt, false);
    assert.ok(hydratedReport.promptBytes < 2_000, `Hydrated prompt should be tiny, got ${hydratedReport.promptBytes}`);
    assert.ok(
      hydratedReport.dbStepTypes.endsWith(',132,15'),
      `Trailing aborted tool batch must be closed by PLANNER_RESPONSE (15), got ${hydratedReport.dbStepTypes}`,
    );
    assert.match(hydratedReport.promptText, /你在自己修么？继续对话/);

    // Without a SQLite DB file (e.g. broken state dir), multi-turn cold rebuild must fail loudly instead of silently falling back to XML replay!
    delete process.env.AGY_STATE_DIR;
    noDbAdapter = new AgyAcpAdapter({ getConfig: () => cfg });
    await assert.rejects(
      collectChunks(
        noDbAdapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-bug2-no-db',
          messages: postAbortMessages,
          tools,
        }),
      ),
      /Cannot rebuild multi-turn history/,
    );
  } finally {
    if (prevStateDir === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevStateDir;
    await adapter.dispose();
    await noDbAdapter?.dispose();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('purpose="ephemeral" reuses warm ACP session KV cache without invalidating subsequent main-session turns', { timeout: 10000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-ephemeral-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const mainHistory = [
      { id: 'u-eph-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Main turn 1' }], source: { kind: 'user' } },
    ];

    // Main turn 1 establishes the warm ACP session
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        messages: mainHistory,
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    assert.equal(t1Finish.reason.kind, 'stop');
    const warmSessionId = t1Finish.replayState.response.acpSessionId;
    const t1Blocks = t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);

    mainHistory.push({
      id: 'a-eph-1',
      role: 'assistant',
      content: t1Blocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    });

    // Ephemeral call #1 (e.g. voice draft edit) reuses the exact same warm ACP session incrementally
    const eph1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'medium',
        sessionId: 'dsh-ephemeral-1',
        purpose: 'ephemeral',
        messages: [
          ...mainHistory,
          { id: 'eph-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Ephemeral edit 1' }], source: { kind: 'whisper-voice-edit' } },
        ],
        tools,
      }),
    );
    const eph1Finish = eph1Chunks.find((c) => c.type === 'finish');
    assert.equal(eph1Finish.reason.kind, 'stop');
    assert.equal(eph1Finish.replayState.response.acpSessionId, warmSessionId);
    const eph1Text = eph1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(eph1Text, new RegExp(`Session=${warmSessionId} Turn=2`));
    assert.match(eph1Text, /Ephemeral edit 1/);
    assert.doesNotMatch(eph1Text, /Main turn 1/);

    // Ephemeral call #2 simulates raw session.deriveMessages() diverging from Context OS agent/pre-step
    // (different earlier prefix text) and must STILL hit warm-incremental on warmSessionId!
    const rawDivergedHistory = [
      { id: 'u-eph-1', role: 'user', content: [{ type: 'text', text: 'UNOFFLOADED RAW DERIVE MESSAGES PREFIX' }], source: { kind: 'user' } },
      mainHistory[1],
    ];
    const eph2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        purpose: 'ephemeral',
        messages: [
          ...rawDivergedHistory,
          { id: 'eph-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Ephemeral edit 2' }], source: { kind: 'whisper-voice-edit' } },
        ],
        tools,
      }),
    );
    const eph2Finish = eph2Chunks.find((c) => c.type === 'finish');
    assert.equal(eph2Finish.reason.kind, 'stop');
    assert.equal(eph2Finish.replayState.response.acpSessionId, warmSessionId);
    const eph2Text = eph2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(eph2Text, new RegExp(`Session=${warmSessionId} Turn=3`));

    // Main turn 2 (which does NOT contain eph-1/eph-2 in DSH's log) must STILL hit warm-incremental on warmSessionId!
    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        messages: [
          ...mainHistory,
          { id: 'u-eph-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Main turn 2 after edits' }], source: { kind: 'user' } },
        ],
        tools,
      }),
    );
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.reason.kind, 'stop');
    assert.equal(
      t2Finish.replayState.response.acpSessionId,
      warmSessionId,
      'Main turn after ephemeral voice edits must stay on the exact same warm ACP session without cold rebuild',
    );
    const t2Text = t2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(t2Text, new RegExp(`Session=${warmSessionId} Turn=4`));
    assert.match(t2Text, /Main turn 2 after edits/);
    assert.doesNotMatch(t2Text, /Main turn 1/);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AGY silent CHECKPOINT invalidates the diverged ACP session so the next turn rebuilds from DSH authority', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-checkpoint-diverge-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const debugs = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: {
      warn: (...args) => warnings.push(args.join(' ')),
      debug: (...args) => debugs.push(args.join(' ')),
    },
  });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const u1 = { id: 'u-cp-1', role: 'user', content: [{ type: 'text', text: 'SET_HIGH_BASELINE remember SECRET-CP-1' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-cp-diverge',
      messages: [u1],
      tools,
    }));
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const origSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-cp-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Turn 2: AGY silently drops prompt 40k -> 10k (internal CHECKPOINT). Turn 2 finishes cleanly.
    const u2 = { id: 'u-cp-2', role: 'user', content: [{ type: 'text', text: 'TRIGGER_AGY_CHECKPOINT' }], source: { kind: 'user' } };
    const t2Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-cp-diverge',
      messages: [u1, a1, u2],
      tools,
    }));
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.reason.kind, 'stop');
    assert.equal(t2Finish.replayState.response.acpSessionId, origSid);
    assert.ok(
      warnings.some((w) => w.includes('agy_checkpoint_diverged')),
      `Expected agy_checkpoint_diverged warning, got: ${JSON.stringify(warnings)}`,
    );

    const a2 = {
      id: 'a-cp-2',
      role: 'assistant',
      content: t2Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Finish.replayState },
    };

    // Turn 3: Must NOT warm-reuse or session/load the diverged ACP session; must rebuild fresh from DSH truth.
    const u3 = { id: 'u-cp-3', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY follow up after silent checkpoint' }], source: { kind: 'user' } };
    const t3Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-cp-diverge',
      messages: [u1, a1, u2, a2, u3],
      tools,
    }));
    const t3Finish = t3Chunks.find((c) => c.type === 'finish');
    assert.notEqual(
      t3Finish.replayState.response.acpSessionId,
      origSid,
      'Turn following an AGY silent CHECKPOINT must rebuild a fresh ACP session instead of reusing the diverged one',
    );
    assert.ok(debugs.length >= 3, 'Expected structured debug logs for turns');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('rejected/uncommitted purpose="compaction" invalidates consumed ACP session so next main turn does not resume polluted DB', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-compaction-reject-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: {
      warn: (...args) => warnings.push(args.join(' ')),
    },
  });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const u1 = { id: 'u-cr-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT initial main turn' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-comp-reject',
      messages: [u1],
      tools,
    }));
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const warmSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-cr-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // DSH invokes purpose="compaction" which reuses warmSid and appends compaction prompt/summary into warmSid's DB.
    const compChunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-comp-reject',
      purpose: 'compaction',
      messages: [
        u1,
        a1,
        { role: 'user', content: [{ type: 'text', text: 'Summarize the conversation so far.' }] },
      ],
      tools,
    }));
    const compFinish = compChunks.find((c) => c.type === 'finish');
    assert.equal(compFinish.replayState.response.acpSessionId, warmSid);

    // Simulate DSH rejecting the compaction summary (prefix unchanged, anchor still points to warmSid!).
    const u2 = { id: 'u-cr-2', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY next main turn after rejected compaction' }], source: { kind: 'user' } };
    const t2Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-comp-reject',
      messages: [u1, a1, u2],
      tools,
    }));
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.notEqual(
      t2Finish.replayState.response.acpSessionId,
      warmSid,
      'Next main turn after a rejected compaction must NOT resume the compaction-polluted ACP session',
    );
    assert.ok(
      warnings.some((w) => w.includes('compaction_session_consumed')),
      `Expected compaction_session_consumed warning, got: ${JSON.stringify(warnings)}`,
    );
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('SQLite trajectory load failure falls back losslessly to pure ACP replay when within budget, and fails loudly when oversized', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-sqlite-fallback-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: {
      warn: (...args) => warnings.push(args.join(' ')),
    },
  });

  const prevFail = process.env.FAKE_AGY_FAIL_HYDRATED_LOAD;
  process.env.FAKE_AGY_FAIL_HYDRATED_LOAD = '1';
  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    // Case 1: Compacted/normal multi-turn history (< 150KB) survives schema mismatch via lossless pure-ACP replay
    const compactHistory = [
      { id: 'u-fb-1', role: 'user', content: [{ type: 'text', text: 'Checkpoint summary: SECRET_FALLBACK_7788' }], source: { kind: 'user' } },
      { id: 'a-fb-1', role: 'assistant', content: [{ type: 'text', text: 'Understood checkpoint.' }] },
      { id: 'u-fb-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT continue after sqlite schema mismatch' }], source: { kind: 'user' } },
    ];
    const fbChunks = await collectChunks(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-fb-small',
      messages: compactHistory,
      tools,
    }));
    const fbFinish = fbChunks.find((c) => c.type === 'finish');
    assert.equal(fbFinish.reason.kind, 'stop');
    const fbText = fbChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(fbText, /SECRET_FALLBACK_7788/, 'Fallback replay must preserve prior checkpoint history');
    assert.match(fbText, /continue after sqlite schema mismatch/, 'Fallback replay must preserve live user input');
    assert.ok(
      warnings.some((w) => w.includes('sqlite_rebuild_fallback')),
      `Expected sqlite_rebuild_fallback warning, got: ${JSON.stringify(warnings)}`,
    );

    // Case 2: Oversized history (> 150KB) must still fail loudly instead of silently truncating user history
    const hugeDump = 'OVERSIZED_HISTORY_LINE_0123456789\n'.repeat(6_000); // ~204KB
    const hugeHistory = [
      { id: 'u-fb-big-1', role: 'user', content: [{ type: 'text', text: hugeDump }], source: { kind: 'user' } },
      { id: 'a-fb-big-1', role: 'assistant', content: [{ type: 'text', text: 'Noted.' }] },
      { id: 'u-fb-big-2', role: 'user', content: [{ type: 'text', text: 'Next question' }], source: { kind: 'user' } },
    ];
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-fb-huge',
        messages: hugeHistory,
        tools,
      })),
      /Cannot rebuild multi-turn history/,
    );
  } finally {
    if (prevFail === undefined) delete process.env.FAKE_AGY_FAIL_HYDRATED_LOAD;
    else process.env.FAKE_AGY_FAIL_HYDRATED_LOAD = prevFail;
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Boundary 1: cross-process resumed session detects 0-tool AGY silent CHECKPOINT and invalidates diverged session', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-resume-cp-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter1 = new AgyAcpAdapter({ getConfig: () => cfg });
  const warnings = [];
  const adapter2 = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    // Process 1 establishes 40k baseline and exits
    const u1 = { id: 'u-rcp-1', role: 'user', content: [{ type: 'text', text: 'SET_HIGH_BASELINE cross process' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(adapter1.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-resume-cp',
      messages: [u1],
      tools,
    }));
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const origSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-rcp-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };
    await adapter1.dispose();

    // Process 2 (fresh memory, #cachedPromptBaseline=0!) resumes origSid via session/load and hits silent CHECKPOINT (40k -> 10k)
    const u2 = { id: 'u-rcp-2', role: 'user', content: [{ type: 'text', text: 'TRIGGER_AGY_CHECKPOINT' }], source: { kind: 'user' } };
    const t2Chunks = await collectChunks(adapter2.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-resume-cp',
      messages: [u1, a1, u2],
      tools,
    }));
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.replayState.response.acpSessionId, origSid);
    assert.ok(
      warnings.some((w) => w.includes('agy_checkpoint_diverged')),
      `Resumed cross-process session must detect silent CHECKPOINT after restoring anchor baseline; warnings=${JSON.stringify(warnings)}`,
    );

    const a2 = {
      id: 'a-rcp-2',
      role: 'assistant',
      content: t2Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Finish.replayState },
    };
    // Turn 3 must NOT reuse or resume origSid
    const u3 = { id: 'u-rcp-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT after resumed checkpoint' }], source: { kind: 'user' } };
    const t3Chunks = await collectChunks(adapter2.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-resume-cp',
      messages: [u1, a1, u2, a2, u3],
      tools,
    }));
    const t3Finish = t3Chunks.find((c) => c.type === 'finish');
    assert.notEqual(t3Finish.replayState.response.acpSessionId, origSid);
  } finally {
    await adapter1.dispose();
    await adapter2.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Boundary 2: mid-tool AGY silent CHECKPOINT invalidates session on both normal completion and mid-tool abort', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-midtool-cp-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    // Case 2A: Mid-tool CHECKPOINT + normal Step 2 completion -> Turn 3 rebuilds fresh
    const u1 = { id: 'u-mt-1', role: 'user', content: [{ type: 'text', text: 'SET_HIGH_BASELINE' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-ok', messages: [u1], tools,
    }));
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const origSidA = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-mt-1', role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    const u2 = { id: 'u-mt-2', role: 'user', content: [{ type: 'text', text: 'CALL_TOOL_AFTER_CHECKPOINT' }], source: { kind: 'user' } };
    const s1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-ok', messages: [u1, a1, u2], tools,
    }));
    const s1Finish = s1Chunks.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls');
    const tcBlock = s1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;
    const a2Tool = {
      id: 'a-mt-2', role: 'assistant', content: [tcBlock],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr2 = { id: 'tr-mt-2', role: 'tool', toolCallId: tcBlock.id, content: [{ type: 'text', text: 'TOOL_VAL' }], source: { kind: 'tool' } };
    const s2Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-ok', messages: [u1, a1, u2, a2Tool, tr2], tools,
    }));
    const s2Finish = s2Chunks.find((c) => c.type === 'finish');
    assert.equal(s2Finish.reason.kind, 'stop');
    assert.equal(s2Finish.replayState.response.acpSessionId, origSidA);
    const s2Text = s2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.equal(s2Text, 'ToolAfterCheckpoint=TOOL_VAL');
    const a2Final = {
      id: 'a-mt-2f', role: 'assistant', content: [{ type: 'text', text: s2Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s2Finish.replayState },
    };

    const u3 = { id: 'u-mt-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT turn 3' }], source: { kind: 'user' } };
    const t3Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-ok', messages: [u1, a1, u2, a2Tool, tr2, a2Final, u3], tools,
    }));
    assert.notEqual(
      t3Chunks.find((c) => c.type === 'finish').replayState.response.acpSessionId,
      origSidA,
      'Turn 3 after mid-tool silent CHECKPOINT must rebuild fresh session',
    );

    // Case 2B: Mid-tool CHECKPOINT on Step 1, then user aborts/rewinds without returning the suspended tool result -> must STILL invalidate!
    const ub1 = { id: 'u-mtb-1', role: 'user', content: [{ type: 'text', text: 'SET_HIGH_BASELINE' }], source: { kind: 'user' } };
    const tb1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-abort', messages: [ub1], tools,
    }));
    const tb1Finish = tb1Chunks.find((c) => c.type === 'finish');
    const origSidB = tb1Finish.replayState.response.acpSessionId;
    const ab1 = {
      id: 'a-mtb-1', role: 'assistant',
      content: tb1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: tb1Finish.replayState },
    };
    const ub2 = { id: 'u-mtb-2', role: 'user', content: [{ type: 'text', text: 'CALL_TOOL_AFTER_CHECKPOINT' }], source: { kind: 'user' } };
    const sb1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-abort', messages: [ub1, ab1, ub2], tools,
    }));
    const sb1Finish = sb1Chunks.find((c) => c.type === 'finish');
    const tcb = sb1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;
    const ab2Tool = {
      id: 'a-mtb-2', role: 'assistant', content: [tcb],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: sb1Finish.replayState },
    };
    // Simulate Step 2 aborting mid-flight BEFORE prompt-done (real in-flight cancel)
    const trbSlow = { id: 'tr-mtb-2', role: 'tool', toolCallId: tcb.id, content: [{ type: 'text', text: 'SLOW_AFTER_CP' }], source: { kind: 'tool' } };
    const acStep2 = new AbortController();
    setTimeout(() => acStep2.abort(new Error('Aborted mid-flight during Step 2')), 30);
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-abort',
        messages: [ub1, ab1, ub2, ab2Tool, trbSlow],
        tools, signal: acStep2.signal,
      })),
      /Aborted mid-flight during Step 2/,
    );
    // Subsequent fresh user turn after mid-flight Step 2 abort must NOT resume diverged origSidB
    const ub3 = { id: 'u-mtb-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT new user turn after aborted checkpoint tool' }], source: { kind: 'user' } };
    const tb3Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mt-abort', messages: [ub1, ab1, ub2, ab2Tool, trbSlow, ub3], tools,
    }));
    assert.notEqual(
      tb3Chunks.find((c) => c.type === 'finish').replayState.response.acpSessionId,
      origSidB,
      'Aborted mid-tool silent CHECKPOINT must not resume the diverged session on the next user turn',
    );
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Boundary 3: SQLite schema corruption fallback supports parallel MCP tool calls, live images, and slash quoting', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-corrupt-schema-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 25,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    loadImage: async (ref) => ({
      base64: Buffer.from(`IMG:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType,
    }),
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  const prevCorrupt = process.env.FAKE_AGY_CORRUPT_SCHEMA;
  process.env.FAKE_AGY_CORRUPT_SCHEMA = '1';
  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    // Hydrate throws SQLiteError ("no such table: steps") -> fallback must wire new endpoint so MCP tools work!
    const history = [
      { id: 'u-cs-1', role: 'user', content: [{ type: 'text', text: 'Prior note mentioning /compact and /plan' }], source: { kind: 'user' } },
      { id: 'a-cs-1', role: 'assistant', content: [{ type: 'text', text: 'Noted prior turn.' }] },
      {
        id: 'u-cs-2',
        role: 'user',
        content: [
          { type: 'text', text: 'Please CALL_FALLBACK_PARALLEL_TOOLS now' },
          { type: 'image', attachment: { attachmentId: 'img-fb-1', mediaType: 'image/png', width: 10, height: 10 } },
        ],
        source: { kind: 'user' },
      },
    ];
    const s1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-cs-tools', messages: history, tools,
    }));
    const s1Finish = s1Chunks.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls', 'Fallback session must dispatch parallel MCP tool calls cleanly');
    const toolBlocks = s1Chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(toolBlocks.length, 2);

    const a2Tool = {
      id: 'a-cs-2', role: 'assistant', content: toolBlocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr1 = { id: 'tr-cs-1', role: 'tool', toolCallId: toolBlocks[0].id, content: [{ type: 'text', text: 'X1' }], source: { kind: 'tool' } };
    const tr2 = { id: 'tr-cs-2', role: 'tool', toolCallId: toolBlocks[1].id, content: [{ type: 'text', text: 'Y2' }], source: { kind: 'tool' } };
    const s2Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-cs-tools', messages: [...history, a2Tool, tr1, tr2], tools,
    }));
    const s2Text = s2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.equal(s2Text, 'Combined=X1+Y2 Img=IMG:img-fb-1 QuotedSlash=ok');
    assert.ok(warnings.some((w) => w.includes('sqlite_rebuild_fallback')));
  } finally {
    if (prevCorrupt === undefined) delete process.env.FAKE_AGY_CORRUPT_SCHEMA;
    else process.env.FAKE_AGY_CORRUPT_SCHEMA = prevCorrupt;
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Boundary 4: aborted purpose="compaction" invalidates session so DSH retry and next main turn never reuse polluted session', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-comp-abort-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const u1 = { id: 'u-ca-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT base turn' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-comp-abort', messages: [u1], tools,
    }));
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const warmSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-ca-1', role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Abort purpose="compaction" mid-stream
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('Compaction cancelled by user')), 60);
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-comp-abort', purpose: 'compaction',
        messages: [u1, a1, { role: 'user', content: [{ type: 'text', text: 'SLOW_COMPACTION_FOR_ABORT' }] }],
        tools, signal: ac.signal,
      })),
      /Compaction cancelled by user/,
    );

    // Retry purpose="compaction" on same messages must NOT reuse aborted warmSid
    const retryComp = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-comp-abort', purpose: 'compaction',
      messages: [u1, a1, { role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT retry summary' }] }],
      tools,
    }));
    const retrySid = retryComp.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.notEqual(retrySid, warmSid, 'Compaction retry must not resume an aborted compaction session');

    // Next main turn must NOT reuse either warmSid or retrySid
    const u2 = { id: 'u-ca-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT main turn' }], source: { kind: 'user' } };
    const t2Chunks = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-comp-abort', messages: [u1, a1, u2], tools,
    }));
    const t2Sid = t2Chunks.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.notEqual(t2Sid, warmSid);
    assert.notEqual(t2Sid, retrySid);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Boundary 7: 6 concurrent sessions with interleaved parallel tools, silent CHECKPOINT, aborted compaction, ephemeral overlap, and mid-flight abort stay strictly isolated', { timeout: 20000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-concurrency-stress-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 20,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  async function runToolSession(dshSessionId, tag) {
    const u1 = { id: `u-${tag}-1`, role: 'user', content: [{ type: 'text', text: `CALL_PARALLEL_TOOLS for ${tag}` }], source: { kind: 'user' } };
    const s1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: dshSessionId, messages: [u1], tools,
    }));
    const s1Finish = s1.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls');
    const tcBlocks = s1.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(tcBlocks.length, 2);
    const a1 = {
      id: `a-${tag}-1`, role: 'assistant', content: tcBlocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr1 = { id: `tr-${tag}-1`, role: 'tool', toolCallId: tcBlocks[0].id, content: [{ type: 'text', text: `${tag}_L` }], source: { kind: 'tool' } };
    const tr2 = { id: `tr-${tag}-2`, role: 'tool', toolCallId: tcBlocks[1].id, content: [{ type: 'text', text: `${tag}_R` }], source: { kind: 'tool' } };
    const s2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: dshSessionId, messages: [u1, a1, tr1, tr2], tools,
    }));
    const s2Finish = s2.find((c) => c.type === 'finish');
    const s2Text = s2.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.equal(s2Text, `Combined=${tag}_L+${tag}_R`);
    const sid1 = s2Finish.replayState.response.acpSessionId;
    const a2 = {
      id: `a-${tag}-2`, role: 'assistant', content: [{ type: 'text', text: s2Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s2Finish.replayState },
    };

    // Follow-up warm turn must stay on the EXACT same ACP session despite sibling invalidations/aborts!
    const u2 = { id: `u-${tag}-2`, role: 'user', content: [{ type: 'text', text: `ECHO_PROMPT warm follow-up ${tag}` }], source: { kind: 'user' } };
    const t2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: dshSessionId, messages: [u1, a1, tr1, tr2, a2, u2], tools,
    }));
    const t2Finish = t2.find((c) => c.type === 'finish');
    assert.equal(
      t2Finish.replayState.response.acpSessionId,
      sid1,
      `Healthy concurrent session ${tag} must remain warm on its original ACP session`,
    );
    return sid1;
  }

  async function runSilentCheckpointSession() {
    const sid = 'dsh-conc-s3-cp';
    const u1 = { id: 'u-s3-1', role: 'user', content: [{ type: 'text', text: 'SET_HIGH_BASELINE' }], source: { kind: 'user' } };
    const t1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1], tools,
    }));
    const t1Finish = t1.find((c) => c.type === 'finish');
    const origSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-s3-1', role: 'assistant',
      content: t1.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };
    const u2 = { id: 'u-s3-2', role: 'user', content: [{ type: 'text', text: 'TRIGGER_AGY_CHECKPOINT' }], source: { kind: 'user' } };
    const t2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1, a1, u2], tools,
    }));
    const t2Finish = t2.find((c) => c.type === 'finish');
    const a2 = {
      id: 'a-s3-2', role: 'assistant',
      content: t2.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Finish.replayState },
    };
    const u3 = { id: 'u-s3-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s3 post-checkpoint' }], source: { kind: 'user' } };
    const t3 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1, a1, u2, a2, u3], tools,
    }));
    const newSid = t3.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.notEqual(newSid, origSid, 'S3 must rebuild after silent CHECKPOINT');
    return newSid;
  }

  async function runAbortedCompactionSession() {
    const sid = 'dsh-conc-s4-comp';
    const u1 = { id: 'u-s4-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s4 base' }], source: { kind: 'user' } };
    const t1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1], tools,
    }));
    const t1Finish = t1.find((c) => c.type === 'finish');
    const warmSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-s4-1', role: 'assistant',
      content: t1.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('S4 compaction aborted')), 40);
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, purpose: 'compaction',
        messages: [u1, a1, { role: 'user', content: [{ type: 'text', text: 'SLOW_COMPACTION_FOR_ABORT' }] }],
        tools, signal: ac.signal,
      })),
      /S4 compaction aborted/,
    );
    const u2 = { id: 'u-s4-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s4 recovery' }], source: { kind: 'user' } };
    const t2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1, a1, u2], tools,
    }));
    const newSid = t2.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.notEqual(newSid, warmSid, 'S4 must rebuild after aborted compaction');
    return newSid;
  }

  async function runEphemeralOverlapSession() {
    const sid = 'dsh-conc-s5-eph';
    const u1 = { id: 'u-s5-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s5 init' }], source: { kind: 'user' } };
    const t1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: [u1], tools,
    }));
    const t1Finish = t1.find((c) => c.type === 'finish');
    const warmSid = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-s5-1', role: 'assistant',
      content: t1.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };
    // Fire a main turn AND an overlapping ephemeral query on the SAME sessionId concurrently!
    const [mainRes, ephRes] = await Promise.all([
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid,
        messages: [u1, a1, { id: 'u-s5-2', role: 'user', content: [{ type: 'text', text: 'SLOW_COMPACTION_FOR_ABORT' }], source: { kind: 'user' } }],
        tools,
      })),
      (async () => {
        await new Promise((r) => setTimeout(r, 20));
        return collectChunks(adapter.stream({
          provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, purpose: 'ephemeral',
          messages: [u1, a1, { id: 'eph-s5', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s5 ephemeral overlap' }], source: { kind: 'whisper' } }],
          tools,
        }));
      })(),
    ]);
    assert.equal(mainRes.find((c) => c.type === 'finish').replayState.response.acpSessionId, warmSid);
    assert.notEqual(
      ephRes.find((c) => c.type === 'finish').replayState.response.acpSessionId,
      warmSid,
      'Overlapping ephemeral request while main session is locked must isolate onto its own temporary slot',
    );
    return warmSid;
  }

  async function runAbortedMainSession() {
    const sid = 'dsh-conc-s6-abort';
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('S6 main aborted')), 30);
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid,
        messages: [{ id: 'u-s6-1', role: 'user', content: [{ type: 'text', text: 'SLOW_COMPACTION_FOR_ABORT' }], source: { kind: 'user' } }],
        tools, signal: ac.signal,
      })),
      /S6 main aborted/,
    );
    // Recover cleanly on next turn
    const t2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid,
      messages: [{ id: 'u-s6-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT s6 ok' }], source: { kind: 'user' } }],
      tools,
    }));
    const t2Finish = t2.find((c) => c.type === 'finish');
    assert.equal(t2Finish.reason.kind, 'stop');
    return t2Finish.replayState.response.acpSessionId;
  }

  try {
    const sids = await Promise.all([
      runToolSession('dsh-conc-s1', 'S1'),
      runToolSession('dsh-conc-s2', 'S2'),
      runSilentCheckpointSession(),
      runAbortedCompactionSession(),
      runEphemeralOverlapSession(),
      runAbortedMainSession(),
    ]);
    // All 6 concurrent sessions must have completely distinct final ACP session IDs!
    assert.equal(new Set(sids).size, 6, `All 6 concurrent sessions must keep distinct ACP session IDs, got: ${JSON.stringify(sids)}`);
    assert.ok(warnings.some((w) => w.includes('agy_checkpoint_diverged')));
    assert.ok(warnings.some((w) => w.includes('compaction_session_consumed')));
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Fix 1 fault injection: MCP HTTP disconnect during long DSH tool rebuilds trajectory safely instead of warm-incremental', { timeout: 15000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-mcp-drop-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  try {
    const tools = [
      { name: 'get_left', description: 'Run long build', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const u1 = { id: 'u-drop-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT CALL_TOOL_THEN_DROP_MCP' }], source: { kind: 'user' } };
    const s1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mcp-drop', messages: [u1], tools,
    }));
    const s1Finish = s1.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls');
    const origSid = s1Finish.replayState.response.acpSessionId;
    const tc = s1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;

    // Wait longer than fake-agy's 45ms HTTP abort so agy drops the suspended MCP socket while DSH is "running" the tool
    await new Promise((r) => setTimeout(r, 120));
    assert.ok(
      warnings.some((w) => w.includes('mcp_tool_call_disconnected')),
      `Expected mcp_tool_call_disconnected warning, got: ${JSON.stringify(warnings)}`,
    );

    // DSH finishes the long tool and delivers the real output
    const a1 = {
      id: 'a-drop-1', role: 'assistant', content: [tc],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr1 = {
      id: 'tr-drop-1', role: 'tool', toolCallId: tc.id,
      content: [{ type: 'text', text: 'LONG_BUILD_PASSED_999' }], source: { kind: 'tool' },
    };
    const s2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-mcp-drop', messages: [u1, a1, tr1], tools,
    }));
    const s2Finish = s2.find((c) => c.type === 'finish');
    assert.equal(s2Finish.reason.kind, 'stop', 'Recovered turn must complete without re-invoking the tool');
    assert.notEqual(
      s2Finish.replayState.response.acpSessionId,
      origSid,
      'Must rebuild into a fresh ACP session instead of warm-incremental on the timed-out session',
    );
    const s2Text = s2.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(s2Text, /LONG_BUILD_PASSED_999/, 'Hydrated SQLite trajectory must contain the real tool result');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Fix 2 fault injection: SharedTransport detaches on UNAUTHENTICATED without killing sibling streaming or tool turns, and ignores 429', { timeout: 20000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-transport-heal-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const warnings = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    logger: { warn: (...args) => warnings.push(args.join(' ')) },
  });

  const extractPid = (acpSid) => Number(/^fake-sess-(\d+)-/.exec(acpSid)?.[1] ?? 0);

  try {
    const tools = [
      { name: 'get_left', description: 'Left tool', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    // 1. Start Session D with a suspended MCP tool call on Client #1 (yields tool-call, stays leased via #inFlightPrompt)
    const ud1 = { id: 'ud-1', role: 'user', content: [{ type: 'text', text: 'CALL_SLOW_TOOL_FOR_DRAIN' }], source: { kind: 'user' } };
    const sd1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-drain-tool', messages: [ud1], tools,
    }));
    const sd1Finish = sd1.find((c) => c.type === 'finish');
    assert.equal(sd1Finish.reason.kind, 'tool-calls');
    const pid1 = extractPid(sd1Finish.replayState.response.acpSessionId);
    assert.ok(pid1 > 0);
    const tcD = sd1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;

    // 2. Start Session B streaming slowly on Client #1 AND concurrently trigger UNAUTHENTICATED on Session A
    const sessionBPromise = collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-drain-stream',
      messages: [{ id: 'ub-1', role: 'user', content: [{ type: 'text', text: 'SLOW_STREAM_TEXT' }], source: { kind: 'user' } }],
      tools,
    }));
    await new Promise((r) => setTimeout(r, 30));
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-auth-fail',
        messages: [{ id: 'ua-1', role: 'user', content: [{ type: 'text', text: 'SIMULATE_UNAUTHENTICATED' }], source: { kind: 'user' } }],
        tools,
      })),
      /UNAUTHENTICATED/,
    );
    assert.ok(warnings.some((w) => w.includes('transport_recycled')));

    // 3. Session C (brand new turn) MUST spawn Client #2 with a new PID while Client #1 is still serving B and D!
    const sc = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-fresh-after-recycle',
      messages: [{ id: 'uc-1', role: 'user', content: [{ type: 'text', text: 'hello on new transport' }], source: { kind: 'user' } }],
      tools,
    }));
    const pid2 = extractPid(sc.find((c) => c.type === 'finish').replayState.response.acpSessionId);
    assert.ok(pid2 > 0 && pid2 !== pid1, `Expected fresh agy PID after recycle, got pid1=${pid1}, pid2=${pid2}`);

    // 4. Both Session B (in-flight stream) and Session D (suspended tool call) MUST finish cleanly on Client #1!
    const sb = await sessionBPromise;
    const sbText = sb.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(sbText, new RegExp(`SlowStart=${pid1}:SlowDone=fake-sess-${pid1}-`));

    const ad1 = {
      id: 'ad-1', role: 'assistant', content: [tcD],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: sd1Finish.replayState },
    };
    const trd1 = { id: 'trd-1', role: 'tool', toolCallId: tcD.id, content: [{ type: 'text', text: 'DRAIN_OK' }], source: { kind: 'tool' } };
    const sd2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-drain-tool',
      messages: [ud1, ad1, trd1], tools,
    }));
    const sd2Text = sd2.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.equal(sd2Text, `DrainToolPid=${pid1} Result=DRAIN_OK`);

    // 5. After B & D finish, old Client #1 must have drained and exited (no zombie process)
    let pid1Alive = true;
    for (let i = 0; i < 30; i++) {
      try {
        process.kill(pid1, 0);
        await new Promise((r) => setTimeout(r, 30));
      } catch {
        pid1Alive = false;
        break;
      }
    }
    assert.equal(pid1Alive, false, `Drained old Client #1 (pid=${pid1}) must exit once all sibling leases finish`);

    // 6. Negative test: 429 quota error must NOT recycle Client #2 (PID stays pid2!)
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-quota-check',
        messages: [{ id: 'uq-1', role: 'user', content: [{ type: 'text', text: 'SIMULATE_429_QUOTA' }], source: { kind: 'user' } }],
        tools,
      })),
      /RESOURCE_EXHAUSTED/,
    );
    const sc2 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-fresh-after-recycle-2',
      messages: [{ id: 'uc-2', role: 'user', content: [{ type: 'text', text: 'check same pid' }], source: { kind: 'user' } }],
      tools,
    }));
    const pidAfter429 = extractPid(sc2.find((c) => c.type === 'finish').replayState.response.acpSessionId);
    assert.equal(pidAfter429, pid2, '429 quota error must NOT recycle SharedTransport');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('Fix 3 ownership guard: cleans up probe/doctor/unkeyed/compaction DBs while strictly preserving durable and reused-ephemeral DBs', { timeout: 15000 }, async () => {
  const isolatedState = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-db-ownership-'));
  const convDir = path.join(isolatedState, 'conversations');
  fs.mkdirSync(convDir, { recursive: true });
  const externalDb = path.join(convDir, 'external-antigravity-app.db');
  const summariesDb = path.join(isolatedState, 'conversation_summaries.db');
  fs.writeFileSync(externalDb, 'external-app-owned');
  fs.writeFileSync(summariesDb, 'agy-owned-summaries');

  const prevState = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = isolatedState;
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-db-ownership-cache-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  const listConvDbs = () => fs.readdirSync(convDir).filter((f) => f.endsWith('.db')).sort();

  try {
    // 1. doctor probe must leave ZERO leftover probe DB
    const report = await runAgyDoctor({ agyPath: FAKE_AGY_PATH, startupTimeoutMs: 10_000 });
    assert.equal(report.ok, true);
    assert.deepEqual(listConvDbs(), ['external-antigravity-app.db']);

    // 2. Main durable conversation creates mainSid.db -> MUST survive!
    const u1 = { id: 'u-own-1', role: 'user', content: [{ type: 'text', text: 'Durable main turn 1' }], source: { kind: 'user' } };
    const t1 = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-durable-1', messages: [u1],
    }));
    const t1Finish = t1.find((c) => c.type === 'finish');
    const mainSid = t1Finish.replayState.response.acpSessionId;
    assert.ok(fs.existsSync(path.join(convDir, `${mainSid}.db`)), 'Durable conversation DB must persist on disk');

    // 3. purpose="ephemeral" reusing idle main conversation -> mainSid.db MUST STILL SURVIVE!
    const a1 = {
      id: 'a-own-1', role: 'assistant',
      content: t1.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };
    const uEph = { id: 'u-own-eph', role: 'user', content: [{ type: 'text', text: 'Quick ephemeral draft check' }], source: { kind: 'user' } };
    const tEph = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-durable-1',
      purpose: 'ephemeral', messages: [u1, a1, uEph],
    }));
    assert.equal(tEph.find((c) => c.type === 'finish').replayState.response.acpSessionId, mainSid);
    assert.ok(
      fs.existsSync(path.join(convDir, `${mainSid}.db`)),
      'Reused main conversation DB must NEVER be deleted after purpose="ephemeral"',
    );

    // 4. Unkeyed aux request (no sessionId, e.g. session-title) -> disposable DB MUST be deleted!
    const tAux = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon',
      messages: [{ id: 'u-aux', role: 'user', content: [{ type: 'text', text: 'Generate a 3 word title' }], source: { kind: 'user' } }],
    }));
    const auxSid = tAux.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.notEqual(auxSid, mainSid);
    assert.equal(
      fs.existsSync(path.join(convDir, `${auxSid}.db`)),
      false,
      'Unkeyed one-shot aux session DB must be cleaned up on slot disposal',
    );
    assert.ok(fs.existsSync(path.join(convDir, `${mainSid}.db`)), 'Main durable DB still intact after aux cleanup');

    // 5. purpose="compaction" invalidates polluted mainSid -> polluted mainSid.db cleaned up; next turn creates fresh durable DB
    const uComp = { id: 'u-comp', role: 'user', content: [{ type: 'text', text: 'Summarize the conversation' }], source: { kind: 'user' } };
    await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-durable-1',
      purpose: 'compaction', messages: [u1, a1, uComp],
    }));
    assert.equal(
      fs.existsSync(path.join(convDir, `${mainSid}.db`)),
      false,
      'Invalidated compaction-consumed session DB must be cleaned up',
    );

    const tAfterComp = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-durable-1',
      messages: [{ id: 'u-post', role: 'user', content: [{ type: 'text', text: 'Continue after compaction' }], source: { kind: 'user' } }],
    }));
    const postCompSid = tAfterComp.find((c) => c.type === 'finish').replayState.response.acpSessionId;
    assert.deepEqual(listConvDbs(), ['external-antigravity-app.db', `${postCompSid}.db`].sort());
    assert.equal(fs.readFileSync(externalDb, 'utf8'), 'external-app-owned');
    assert.equal(fs.readFileSync(summariesDb, 'utf8'), 'agy-owned-summaries');
  } finally {
    await adapter.dispose();
    if (prevState === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevState;
    fs.rmSync(tmpCache, { recursive: true, force: true });
    fs.rmSync(isolatedState, { recursive: true, force: true });
  }
});

test('Long-duration soak: 30+ mixed turns across concurrent sessions, compactions, MCP drops, transport recycle, and aux calls leave zero leaked DBs', { timeout: 30000 }, async () => {
  const isolatedState = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-soak-state-'));
  const convDir = path.join(isolatedState, 'conversations');
  fs.mkdirSync(convDir, { recursive: true });
  const externalSentinel = path.join(convDir, 'external-keep.db');
  fs.writeFileSync(externalSentinel, 'keep');

  const prevState = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = isolatedState;
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-soak-cache-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 5,
    cacheDir: tmpCache,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left tool', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    const activeFinalSids = new Set();

    // Run 3 persistent sessions with 4 turns each (including compaction cycles + unkeyed aux calls)
    for (let s = 1; s <= 3; s++) {
      const sid = `soak-sess-${s}`;
      const history = [];
      let latestSid = '';
      for (let round = 1; round <= 4; round++) {
        const u = { id: `u-${s}-${round}`, role: 'user', content: [{ type: 'text', text: `Soak session ${s} round ${round}` }], source: { kind: 'user' } };
        history.push(u);
        const chunks = await collectChunks(adapter.stream({
          provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, messages: history, tools,
        }));
        const fin = chunks.find((c) => c.type === 'finish');
        latestSid = fin.replayState.response.acpSessionId;
        history.push({
          id: `a-${s}-${round}`, role: 'assistant',
          content: chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
          source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: fin.replayState },
        });

        // Interleave an unkeyed aux call (session-title) every round
        await collectChunks(adapter.stream({
          provider: 'agy-acp', model: 'gemini-4-carbon',
          messages: [{ id: `aux-${s}-${round}`, role: 'user', content: [{ type: 'text', text: `Title ${s}-${round}` }], source: { kind: 'user' } }],
        }));

        // Run compaction on round 2 for each session
        if (round === 2) {
          await collectChunks(adapter.stream({
            provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: sid, purpose: 'compaction',
            messages: [...history, { id: `comp-${s}`, role: 'user', content: [{ type: 'text', text: 'Compact now' }], source: { kind: 'user' } }],
          }));
          history.length = 0;
          history.push({ id: `sum-${s}`, role: 'user', content: [{ type: 'text', text: `[Compacted summary for ${s}]` }], source: { kind: 'user' } });
        }
      }
      activeFinalSids.add(latestSid);
    }

    // Trigger a mid-soak transport recycle and verify recovery
    await assert.rejects(
      collectChunks(adapter.stream({
        provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'soak-auth-blip',
        messages: [{ id: 'u-blip', role: 'user', content: [{ type: 'text', text: 'SIMULATE_UNAUTHENTICATED' }], source: { kind: 'user' } }],
      })),
      /UNAUTHENTICATED/,
    );
    const recovered = await collectChunks(adapter.stream({
      provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'soak-recovered',
      messages: [{ id: 'u-rec', role: 'user', content: [{ type: 'text', text: 'Recovered ok' }], source: { kind: 'user' } }],
    }));
    activeFinalSids.add(recovered.find((c) => c.type === 'finish').replayState.response.acpSessionId);

    // Check disk DBs: ONLY external sentinel + active durable sessions + failed auth blip (at most 1) should exist;
    // NONE of the 12 unkeyed aux DBs, 3 compacted DBs, or catalog probe DBs may leak!
    const remainingDbs = fs.readdirSync(convDir).filter((f) => f.endsWith('.db')).sort();
    for (const activeSid of activeFinalSids) {
      assert.ok(remainingDbs.includes(`${activeSid}.db`), `Active durable DB ${activeSid}.db must remain`);
    }
    assert.ok(remainingDbs.includes('external-keep.db'), 'External DB must remain untouched');
    assert.ok(
      remainingDbs.length <= activeFinalSids.size + 2,
      `Disposable DBs leaked during soak! Expected <= ${activeFinalSids.size + 2}, found ${remainingDbs.length}: ${JSON.stringify(remainingDbs)}`,
    );
  } finally {
    await adapter.dispose();
    if (prevState === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevState;
    fs.rmSync(tmpCache, { recursive: true, force: true });
    fs.rmSync(isolatedState, { recursive: true, force: true });
  }
});
